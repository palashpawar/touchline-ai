# AWS deployment (EC2 + S3)

Requires the AWS CLI v2, configured (`aws sts get-caller-identity` works).

```bash
export AWS_REGION=us-east-2 ALLOWED_CIDR=$(curl -s https://checkip.amazonaws.com)/32 INSTANCE_TYPE=m7i-flex.large
```
```bash
deploy/aws/deploy.sh      # create everything (~2 min, then ~2-8 min for the instance to build the app)
```
```bash
deploy/aws/verify.sh      # health, 401 without token, full upload→report run on EC2, S3 listing
```
```bash
DELETE_BUCKET=1 deploy/aws/destroy.sh   # remove everything
```

Get the access token for the web UI:

```bash
aws ssm get-parameter --name /touchline/api_token --with-decryption --query Parameter.Value --output text
```

## What `deploy.sh` creates

* Private S3 bucket: SSE-S3 encryption, public access blocked, TLS-only policy, `touchline/jobs/*` deleted after 7 days.
* IAM role limited to `<bucket>/touchline/*` plus one SSM parameter, and SSM Session Manager (no SSH).
* API token stored as an SSM SecureString.
* Security group allowing port 80 only from `ALLOWED_CIDR` (the script refuses `0.0.0.0/0`).
* One EC2 instance (Amazon Linux 2023, IMDSv2 required, encrypted disk) that runs the Docker Compose stack. Its worker
  processes the video and reads/writes S3 using the instance role (no stored keys).

## The same stack with Terraform

`deploy/terraform/` creates the same resources under the name `touchline-tf`, so it can sit beside a `deploy.sh` stack.
Needs Terraform 1.11 or later. The API token goes straight to Parameter Store and is never written to Terraform's state.

Status: passes `terraform test` and a full create, change and destroy against a simulated AWS (moto). It has not been run on a
real AWS account yet; `deploy.sh` has.

```bash
scripts/fetch_model.sh
tar --exclude=node_modules --exclude=frontend/dist --exclude=frontend/dist-demo --exclude=frontend/demo-public \
    --exclude=.venv --exclude='*.log' -czf deploy/terraform/bundle.tgz \
    Dockerfile docker-compose.yml .dockerignore backend frontend models scripts
cd deploy/terraform
export TF_VAR_allowed_cidr=$(curl -s https://checkip.amazonaws.com)/32
terraform init && terraform test
terraform apply
terraform output -raw state_env > ../aws/.state-touchline-tf.env
../aws/verify.sh touchline-tf
terraform destroy
```

* **Your IP changed?** Export `TF_VAR_allowed_cidr` again and run `terraform apply`. Only the firewall rule changes.
* **New code?** Rebuild the bundle and run `terraform apply`. It replaces the instance.

## Account notes

* **Region-locked organization accounts:** if EC2 is denied outside one region, set `AWS_REGION` to that region.
* **Free-plan accounts:** only free-tier types launch; use `INSTANCE_TYPE=m7i-flex.large` (2 vCPU, 8 GB).
* **Your IP changed?** Run `deploy/aws/allow-my-ip.sh` to allow your current address instead.
* The endpoint is plain HTTP restricted to one IP. Beyond a demo, put it behind TLS (ALB + ACM).

## Verified run (2026-10-23)

us-east-2, `m7i-flex.large`: the EC2 worker processed the demo clip from S3 in 587 s, recovered all four segments, and
wrote all artifacts back to S3. Evidence: [docs/demo/aws/](demo/aws/) and [COMPLIANCE.md](COMPLIANCE.md).
