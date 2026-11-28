variable "project_id" {
  type        = string
  description = "Google Cloud project ID for timed Cloud Run benchmarks."
}

variable "region" {
  type        = string
  default     = "asia-south1"
  description = "Cloud Run and Cloud SQL region."
}

variable "run_id" {
  type        = string
  default     = "dev01"
  description = "Short unique run identifier for billing reconciliation labels."
}

variable "container_image" {
  type        = string
  description = "Artifact Registry OCI image URI for CiteRight."
}

variable "db_tier" {
  type        = string
  default     = "db-f1-micro"
  description = "Cloud SQL PostgreSQL 17 tier."
}

variable "iap_audience" {
  type        = string
  default     = ""
  description = "Expected Cloud Run IAP JWT audience."
}

variable "oauth_issuer" {
  type        = string
  default     = "https://accounts.google.com"
  description = "Expected OIDC or IAP JWT issuer."
}

variable "snapshot_tag" {
  type        = string
  default     = "corpus-fixture-v2"
  description = "Default C1 snapshot tag served by Cloud Run."
}

variable "db_app_password" {
  type        = string
  default     = "citeright_app"
  sensitive   = true
  description = "Application role password for citeright_app inside Cloud SQL."
}
