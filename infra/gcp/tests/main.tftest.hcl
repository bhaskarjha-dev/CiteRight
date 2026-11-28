mock_provider "google" {}
mock_provider "google-beta" {}

run "verify_cloud_run_iap_and_pg17_defaults" {
  command = plan

  variables {
    project_id      = "demo-project-id"
    region          = "asia-south1"
    run_id          = "test01"
    container_image = "asia-south1-docker.pkg.dev/demo-project-id/citeright/api:test"
    iap_audience    = "/projects/123456/locations/asia-south1/services/citeright"
  }

  assert {
    condition     = google_sql_database_instance.pg17.database_version == "POSTGRES_17"
    error_message = "Cloud SQL must target PostgreSQL 17."
  }

  assert {
    condition     = google_cloud_run_v2_service.api.iap_enabled == true
    error_message = "Direct Cloud Run IAP must be enabled."
  }

  assert {
    condition     = google_cloud_run_v2_service.api.template[0].scaling[0].min_instance_count == 0
    error_message = "min_instance_count must stay 0 to avoid idle charges."
  }

  assert {
    condition     = length(google_cloud_run_v2_service.api.template[0].volumes) == 1
    error_message = "Cloud Run service must attach the Cloud SQL Unix socket volume."
  }

  assert {
    condition     = length(google_cloud_run_v2_job.migrate_seed.template[0].template[0].volumes) == 1
    error_message = "Migration and seed job must attach the Cloud SQL Unix socket volume."
  }
}
