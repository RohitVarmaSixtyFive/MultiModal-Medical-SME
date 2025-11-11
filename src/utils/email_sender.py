import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
import logging

logger = logging.getLogger(__name__)

class EmailSender:
    def __init__(self):
        """Initialize email configuration from environment variables."""
        self.smtp_server = os.getenv("SMTP_SERVER", "smtp.gmail.com")
        self.smtp_port = int(os.getenv("SMTP_PORT", "587"))
        self.sender_email = os.getenv("SENDER_EMAIL")
        self.sender_password = os.getenv("SENDER_PASSWORD")
        
        if not self.sender_email or not self.sender_password:
            logger.warning("Email credentials not configured. Set SENDER_EMAIL and SENDER_PASSWORD environment variables.")
    
    def send_email(self, recipient_email: str, subject: str, body: str, body_type: str = "html") -> dict:
        """
        Send an email with the given content.
        
        Args:
            recipient_email: Recipient's email address
            subject: Email subject
            body: Email body content
            body_type: "html" or "plain"
            
        Returns:
            dict: {"success": bool, "message": str}
        """
        if not self.sender_email or not self.sender_password:
            return {"success": False, "message": "Email credentials not configured"}
        
        try:
            # Create message
            message = MIMEMultipart("alternative")
            message["From"] = self.sender_email
            message["To"] = recipient_email
            message["Subject"] = subject
            
            # Add body
            mime_body = MIMEText(body, body_type)
            message.attach(mime_body)
            
            # Connect and send
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.sender_email, self.sender_password)
                server.send_message(message)
            
            logger.info(f"Email sent successfully to {recipient_email}")
            return {"success": True, "message": f"Email sent to {recipient_email}"}
            
        except Exception as e:
            logger.error(f"Failed to send email: {e}", exc_info=True)
            return {"success": False, "message": f"Failed to send email: {str(e)}"}

# Global instance
email_sender = EmailSender()