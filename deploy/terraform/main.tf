# Touchline AI on AWS: the same stack as deploy/aws/deploy.sh, as Terraform. Usage: docs/DEPLOYMENT.md
terraform {
  required_version = ">= 1.11" # write-only arguments keep the API token out of state
  required_providers {
    aws    = { source = "hashicorp/aws", version = "~> 6.0" }
    random = { source = "hashicorp/random", version = "~> 3.7" }
  }
  # shortcut: local state, move to an S3 backend when a second person deploys
}

variable "allowed_cidr" {
  description = "The only address that can reach port 80, e.g. 203.0.113.7/32"
  type        = string
  validation {
    condition     = can(cidrhost(var.allowed_cidr, 0)) && !endswith(var.allowed_cidr, "/0")
    error_message = "Set your own address as a CIDR (203.0.113.7/32). Processing endpoints must not be public."
  }
}

variable "region" {
  type    = string
  default = "us-east-2"
}

variable "stack" {
  description = "Name prefix. Not \"touchline\", which deploy.sh uses."
  type        = string
  default     = "touchline-tf"
}

variable "instance_type" {
  type    = string
  default = "m7i-flex.large"
}

variable "bundle" {
  description = "App archive made by the tar command in docs/DEPLOYMENT.md. A new archive replaces the instance."
  type        = string
  default     = "bundle.tgz"
}

provider "aws" {
  region = var.region
  default_tags { tags = { app = "touchline", stack = var.stack } }
}

data "aws_caller_identity" "me" {}

data "aws_vpc" "default" { default = true }

data "aws_ssm_parameter" "ami" {
  name = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-${local.arch}"
}

locals {
  arch   = can(regex("^[a-z]+[0-9]+g", var.instance_type)) ? "arm64" : "x86_64"
  bucket = "${var.stack}-${data.aws_caller_identity.me.account_id}-${var.region}"
  prefix = "touchline/"
  param  = "/${var.stack}/api_token"

  # replace(), not templatefile(): both files are shared with deploy.sh, and the shell one has its own ${...}
  rendered = { for name in ["user-data.sh.tpl", "iam-policy.json.tpl"] : name =>
    replace(replace(replace(replace(replace(replace(file("${path.module}/../aws/${name}"),
      "__BUCKET__", local.bucket),
      "__PREFIX__", local.prefix),
      "__REGION__", var.region),
      "__ACCOUNT__", data.aws_caller_identity.me.account_id),
      "__PARAM__", local.param),
    "__ARCH__", local.arch)
  }
}

# --- Storage: private, encrypted, TLS only, job files deleted after 7 days ---

resource "aws_s3_bucket" "app" {
  bucket        = local.bucket
  force_destroy = true # the worker writes objects Terraform doesn't track; they expire in 7 days anyway
}

resource "aws_s3_bucket_public_access_block" "app" {
  bucket                  = aws_s3_bucket.app.id
  block_public_acls       = true
  ignore_public_acls      = true
  block_public_policy     = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "app" {
  bucket = aws_s3_bucket.app.id
  rule {
    apply_server_side_encryption_by_default { sse_algorithm = "AES256" }
    bucket_key_enabled = true
  }
}

resource "aws_s3_bucket_ownership_controls" "app" {
  bucket = aws_s3_bucket.app.id
  rule { object_ownership = "BucketOwnerEnforced" }
}

resource "aws_s3_bucket_lifecycle_configuration" "app" {
  bucket = aws_s3_bucket.app.id
  rule {
    id     = "expire-job-artifacts"
    status = "Enabled"
    filter { prefix = "${local.prefix}jobs/" }
    expiration { days = 7 }
    abort_incomplete_multipart_upload { days_after_initiation = 1 }
  }
}

resource "aws_s3_bucket_policy" "app" {
  bucket = aws_s3_bucket.app.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "DenyInsecureTransport"
      Effect    = "Deny"
      Principal = "*"
      Action    = "s3:*"
      Resource  = ["arn:aws:s3:::${local.bucket}", "arn:aws:s3:::${local.bucket}/*"]
      Condition = { Bool = { "aws:SecureTransport" = "false" } }
    }]
  })
  depends_on = [aws_s3_bucket_public_access_block.app]
}

resource "aws_s3_object" "bundle" {
  bucket                 = aws_s3_bucket.app.id
  key                    = "${local.prefix}deploy/bundle.tgz"
  source                 = var.bundle
  source_hash            = filemd5(var.bundle)
  server_side_encryption = "AES256"
}

# --- API token: generated once, stored only in Parameter Store ---

ephemeral "random_password" "token" {
  length  = 48
  special = false
}

resource "aws_ssm_parameter" "token" {
  name             = local.param
  type             = "SecureString"
  value_wo         = ephemeral.random_password.token.result
  value_wo_version = 1 # raise to rotate, then replace the instance
}

# --- Instance role: its own S3 prefix, its own token, and Session Manager instead of SSH ---

resource "aws_iam_role" "ec2" {
  name = "${var.stack}-ec2-role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy" "app" {
  name   = "${var.stack}-app"
  role   = aws_iam_role.ec2.id
  policy = local.rendered["iam-policy.json.tpl"]
}

resource "aws_iam_role_policy_attachment" "ssm" {
  role       = aws_iam_role.ec2.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_instance_profile" "ec2" {
  name = aws_iam_role.ec2.name
  role = aws_iam_role.ec2.name
}

# --- Network and instance ---

resource "aws_security_group" "app" {
  name        = "${var.stack}-sg"
  description = "Touchline AI"
  vpc_id      = data.aws_vpc.default.id
}

resource "aws_vpc_security_group_ingress_rule" "http" {
  security_group_id = aws_security_group.app.id
  cidr_ipv4         = var.allowed_cidr
  ip_protocol       = "tcp"
  from_port         = 80
  to_port           = 80
}

# Terraform removes AWS's default outbound rule, and the bootstrap needs it for dnf, S3 and SSM.
resource "aws_vpc_security_group_egress_rule" "all" {
  security_group_id = aws_security_group.app.id
  cidr_ipv4         = "0.0.0.0/0"
  ip_protocol       = "-1"
}

resource "aws_instance" "app" {
  ami                         = data.aws_ssm_parameter.ami.insecure_value
  instance_type               = var.instance_type
  iam_instance_profile        = aws_iam_instance_profile.ec2.name
  vpc_security_group_ids      = [aws_security_group.app.id]
  user_data                   = local.rendered["user-data.sh.tpl"]
  user_data_replace_on_change = true # it only runs on first boot

  metadata_options {
    http_tokens                 = "required"
    http_endpoint               = "enabled"
    http_put_response_hop_limit = 2 # containers are one hop further away
  }

  root_block_device {
    volume_size = 30
    volume_type = "gp3"
    encrypted   = true
  }

  tags = { Name = var.stack }

  lifecycle {
    ignore_changes       = [ami] # a newer Amazon Linux image shouldn't replace a running server
    replace_triggered_by = [aws_s3_object.bundle.source_hash]
  }

  # The boot script uses these by name, so Terraform can't see that it needs them.
  depends_on = [
    aws_s3_object.bundle,
    aws_ssm_parameter.token,
    aws_iam_role_policy.app,
    aws_vpc_security_group_egress_rule.all,
  ]
}

output "url" {
  value = "http://${aws_instance.app.public_ip}"
}

output "state_env" {
  description = "Same keys as deploy.sh's state file, so verify.sh works unchanged"
  value       = <<-EOT
    STACK=${var.stack}
    AWS_REGION=${var.region}
    BUCKET=${local.bucket}
    PREFIX=${local.prefix}
    ROLE=${aws_iam_role.ec2.name}
    PARAM=${local.param}
    SG=${aws_security_group.app.id}
    INSTANCE_ID=${aws_instance.app.id}
    PUBLIC_IP=${aws_instance.app.public_ip}
  EOT
}
