# Offline: AWS is mocked, so this checks the configuration, not a real deployment.
mock_provider "aws" {
  mock_data "aws_caller_identity" { defaults = { account_id = "123456789012" } }
}

variables {
  allowed_cidr = "203.0.113.7/32"
  bundle       = "main.tf" # any file: only its hash matters here
}

run "locked_down" {
  command = plan

  assert {
    condition     = aws_vpc_security_group_ingress_rule.http.cidr_ipv4 == "203.0.113.7/32" && aws_vpc_security_group_ingress_rule.http.to_port == 80
    error_message = "Only the allowed address may reach port 80."
  }
  assert {
    condition     = aws_vpc_security_group_egress_rule.all.ip_protocol == "-1"
    error_message = "Without outbound access the instance can't install anything."
  }
  assert {
    condition     = one(aws_instance.app.metadata_options).http_tokens == "required" && one(aws_instance.app.metadata_options).http_put_response_hop_limit == 2
    error_message = "IMDSv2 is required, with two hops for the containers."
  }
  assert {
    condition     = one(aws_instance.app.root_block_device).encrypted
    error_message = "The disk must be encrypted."
  }
}

run "templates_filled_in" {
  command = plan

  assert {
    condition     = !can(regex("__[A-Z]+__", "${aws_instance.app.user_data}${aws_iam_role_policy.app.policy}"))
    error_message = "A placeholder was left unfilled."
  }
  assert {
    condition     = jsondecode(aws_iam_role_policy.app.policy).Statement[0].Resource == "arn:aws:s3:::touchline-tf-123456789012-us-east-2/touchline/*"
    error_message = "The role must only reach its own S3 prefix."
  }
}

run "rejects_open_access" {
  command = plan
  variables { allowed_cidr = "0.0.0.0/0" }
  expect_failures = [var.allowed_cidr]
}
