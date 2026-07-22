import os
import smtplib
import ssl
from email.utils import formatdate, make_msgid
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText


def send_email_via_gmail(to_email, subject, html_content):
    smtp_user = os.getenv("GMAIL_SMTP_USER")
    smtp_password = os.getenv("GMAIL_APP_PASSWORD")
    smtp_host = os.getenv("GMAIL_SMTP_HOST", "smtp.gmail.com")
    smtp_port = int(os.getenv("GMAIL_SMTP_PORT", "465"))

    if not smtp_user:
        raise ValueError("GMAIL_SMTP_USER is required")

    if not smtp_password:
        raise ValueError("GMAIL_APP_PASSWORD is required")

    message = MIMEMultipart("alternative")
    message["Subject"] = subject
    message["From"] = smtp_user
    message["To"] = to_email
    sender_domain = smtp_user.split("@", 1)[1] if "@" in smtp_user else smtp_host
    message["Message-ID"] = make_msgid(domain=sender_domain)
    message["Date"] = formatdate(localtime=True)
    message.attach(MIMEText(html_content, "html"))

    context = ssl.create_default_context()
    with smtplib.SMTP_SSL(smtp_host, smtp_port, context=context) as server:
        server.login(smtp_user, smtp_password)
        server.sendmail(smtp_user, [to_email], message.as_string())
