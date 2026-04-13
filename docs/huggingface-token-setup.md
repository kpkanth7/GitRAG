# Hugging Face Token Setup

Use this for the chat model. This is separate from the GitHub token.

## Create Token

```text
Hugging Face -> Settings -> Access Tokens -> New token
```

## Check These

- **Token type:** Fine-grained
- **Token name:** `github-rag-hf-inference`
- **Inference:** Make calls to Inference Providers

## Leave Off

- Write access to Hugging Face repos
- Manage Inference Endpoints
- Webhooks
- Billing
- Jobs
- Organization permissions, unless you intentionally use org billing/endpoints

## Use In App

```bash
HF_TOKEN="hf_your_token_here"
```

Restart Streamlit after changing `.env`.
