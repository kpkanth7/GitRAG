# GitHub Token Setup

Use this only for private GitHub repos. Public repos work without a GitHub token.

## Create Token

```text
GitHub -> Settings -> Developer settings -> Personal access tokens -> Fine-grained tokens -> Generate new token
```

## Check These

- **Token type:** Fine-grained personal access token
- **Token name:** `github-rag-read-only`
- **Resource owner:** your own GitHub username
- **Repository access:** All repositories, or Only select repositories for tighter scope
- **Repository permissions:** Contents -> Read-only
- **Expiration:** 30 or 90 days

## Leave Off

- Contents write access
- Actions write access
- Administration access
- Secrets access
- Workflows write access
- Issues / pull requests write access
- Organization permissions, unless you intentionally need org-owned repos

## Use In App

```bash
GITHUB_TOKEN="github_pat_your_token_here"
```

Restart Streamlit after changing `.env`.

Note: this token only gives access to repos your GitHub account can already read. You cannot use it to read another user's private repos unless they have already granted your account access.
