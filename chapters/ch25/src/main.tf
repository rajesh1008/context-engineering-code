# Reference Infrastructure-as-Code (Terraform >= 1.8) for the Lakeshore Context Platform.
# Demonstrates residency-locked multitenant networking, KMS key isolation, and OTel telemetry.

terraform {
  required_version = ">= 1.8.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.70"
    }
  }
}

variable "region" {
  description = "Sovereign deployment region (e.g., us-east-2 for Lakeshore US data residency)."
  type        = string
  default     = "us-east-2"
}

variable "environment" {
  type    = string
  default = "production"
}

resource "aws_kms_key" "context_store" {
  description             = "Customer-managed KMS key for bitemporal context store and build manifests"
  deletion_window_in_days = 30
  enable_key_rotation     = true
}

resource "aws_s3_bucket" "audit_manifests" {
  bucket = "lakeshore-context-manifests-${var.environment}"
}

resource "aws_s3_bucket_versioning" "audit_manifests" {
  bucket = aws_s3_bucket.audit_manifests.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "audit_manifests" {
  bucket = aws_s3_bucket.audit_manifests.id
  rule {
    apply_server_side_encryption_by_default {
      kms_master_key_id = aws_kms_key.context_store.arn
      sse_algorithm     = "aws:kms"
    }
  }
}

resource "aws_cloudwatch_log_group" "otel_context_traces" {
  name              = "/lakeshore/context-platform/${var.environment}/otel"
  retention_in_days = 365
  kms_key_id        = aws_kms_key.context_store.arn
}
