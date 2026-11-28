terraform {
  required_version = ">= 1.10.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.31"
    }
    google-beta = {
      source  = "hashicorp/google-beta"
      version = "~> 6.31"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

provider "google-beta" {
  project = var.project_id
  region  = var.region
}

locals {
  common_labels = {
    app     = "citeright"
    run_id  = var.run_id
    managed = "terraform"
  }
}

resource "google_secret_manager_secret" "gemini_api_key" {
  secret_id = "citeright-gemini-api-key-${var.run_id}"
  labels    = local.common_labels

  replication {
    auto {}
  }
}

resource "google_secret_manager_secret" "db_password" {
  secret_id = "citeright-db-password-${var.run_id}"
  labels    = local.common_labels

  replication {
    auto {}
  }
}

resource "google_sql_database_instance" "pg17" {
  name                = "citeright-pg17-${var.run_id}"
  database_version    = "POSTGRES_17"
  region              = var.region
  deletion_protection = false

  settings {
    tier        = var.db_tier
    user_labels = local.common_labels
    ip_configuration {
      ipv4_enabled = true
    }
  }
}

resource "google_sql_database" "citeright" {
  name     = "citeright"
  instance = google_sql_database_instance.pg17.name
}

resource "google_cloud_run_v2_service" "api" {
  provider            = google-beta
  name                = "citeright-api-${var.run_id}"
  location            = var.region
  deletion_protection = false
  iap_enabled         = true
  labels              = local.common_labels

  template {
    labels = local.common_labels
    scaling {
      min_instance_count = 0
      max_instance_count = 3
    }

    volumes {
      name = "cloudsql"
      cloud_sql_instance {
        instances = [google_sql_database_instance.pg17.connection_name]
      }
    }

    containers {
      image = var.container_image
      ports {
        container_port = 8080
      }
      volume_mounts {
        name       = "cloudsql"
        mount_path = "/cloudsql"
      }
      env {
        name  = "CITERIGHT_AUTH_MODE"
        value = "iap"
      }
      env {
        name  = "OAUTH_ISSUER"
        value = var.oauth_issuer
      }
      env {
        name  = "OAUTH_AUDIENCE"
        value = var.iap_audience
      }
      env {
        name  = "CITERIGHT_SNAPSHOT_TAG"
        value = var.snapshot_tag
      }
      env {
        name  = "CITERIGHT_RERANK_BACKEND"
        value = "lexical"
      }
      env {
        name  = "CITERIGHT_ALLOWED_HOSTS"
        value = "*.run.app"
      }
      env {
        name  = "DATABASE_URL"
        value = "postgresql://citeright_app:${var.db_app_password}@/citeright?host=/cloudsql/${google_sql_database_instance.pg17.connection_name}"
      }
      env {
        name = "GEMINI_API_KEY"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.gemini_api_key.secret_id
            version = "latest"
          }
        }
      }
    }
  }
}

resource "google_cloud_run_v2_job" "migrate_seed" {
  name     = "citeright-migrate-${var.run_id}"
  location = var.region
  labels   = local.common_labels

  template {
    template {
      volumes {
        name = "cloudsql"
        cloud_sql_instance {
          instances = [google_sql_database_instance.pg17.connection_name]
        }
      }

      containers {
        image   = var.container_image
        command = ["sh", "-c"]
        args    = ["citeright migrate && citeright seed --manifest contracts/c1/fixtures/corpus-fixture-v2/manifest.json"]
        volume_mounts {
          name       = "cloudsql"
          mount_path = "/cloudsql"
        }
        env {
          name  = "DATABASE_ADMIN_URL"
          value = "postgresql://postgres@/citeright?host=/cloudsql/${google_sql_database_instance.pg17.connection_name}"
        }
        env {
          name = "PGPASSWORD"
          value_source {
            secret_key_ref {
              secret  = google_secret_manager_secret.db_password.secret_id
              version = "latest"
            }
          }
        }
      }
    }
  }
}
