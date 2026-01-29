"""
PII scrubbing for email training data.

Replaces personally identifiable information with placeholder tokens
to prevent PII from leaking into fine-tuned models while preserving
writing style and sentence structure.
"""

import re


def scrub_emails(body):
    """Replace email addresses with [EMAIL]."""
    return re.sub(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', '[EMAIL]', body)


def scrub_phone_numbers(body):
    """
    Replace phone numbers with [PHONE].

    Handles: 615.966.1194, 312-802-2561, (615) 966-1194,
    615 966 1194, +1-615-966-1194
    """
    # International prefix optional, then 10 digits with separators
    body = re.sub(r'(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}', '[PHONE]', body)
    return body


def scrub_pii(body, user_email=None):
    """
    Replace PII with placeholder tokens.

    Args:
        body: Email text to scrub
        user_email: Reserved for future use (e.g., preserving user identity)

    Returns:
        Scrubbed text
    """
    body = scrub_emails(body)
    body = scrub_phone_numbers(body)
    return body
