import os
import re
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
import logging
import dotenv

logger = logging.getLogger(__name__)
dotenv.load_dotenv()

HOST_IP = os.environ.get("HOST_IP", "localhost")


def _generate_email_template(task_type: str, content: str, has_attachment: bool, export_format: str = None, title: str = "Untitled") -> tuple:
    """
    Generates professional email subject and body based on task type and attachment status.
    Returns: (subject, html_body)
    """
    import markdown2
    
    # Determine content type label
    content_type_map = {
        "generate_report": "Report",
        "generate_quiz": "Quiz",
        "diagnosis": "Diagnostic Analysis",
        "answer_medical_question": "Medical Information"
    }
    content_type = content_type_map.get(task_type, "Response")
        
    # Generate subject
    subject = f"{content_type}: {title}"
    
    # Convert markdown content to HTML
    content = re.sub(
            f"http://{HOST_IP}:8080/static/images/",
            'data/processed/images/',
            content)
    content_html = markdown2.markdown(
        content,
        extras=["tables", "fenced-code-blocks", "break-on-newline", "header-ids"]
    )
    
    # Generate email body based on whether there's an attachment
    attachment_text = ""
    if has_attachment:
        # Email with attachment - brief introduction only
        intro_text = f"the attached {export_format.upper()} document on <strong>{title}</strong>."
        
        attachment_text = "Please find {intro_text}. If you have any questions or need further clarification, feel free to reach out."
        
    intro_map = {
        "generate_report": f"Below is a comprehensive report on <strong>{title}</strong>:",
        "generate_quiz": f"Below is a quiz on <strong>{title}</strong>:",
        "diagnosis": f"Below is a diagnostic analysis for <strong>{title}</strong>:",
        "answer_medical_question": f"Below is the medical information regarding <strong>{title}</strong>:"
    }
    intro_text = intro_map.get(task_type, f"Below is the response to your query about <strong>{title}</strong>:")

    intro_text = attachment_text + intro_text if has_attachment else intro_text
    
    html_body = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <style>
        body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
        .email-container {{ max-width: 800px; margin: 0 auto; padding: 20px; }}
        .greeting {{ margin-bottom: 20px; }}
        .content {{ background-color: #f9f9f9; padding: 20px; border-radius: 5px; margin: 20px 0; }}
        .signature {{ margin-top: 30px; padding-top: 20px; border-top: 1px solid #ddd; color: #666; }}
        h1, h2, h3 {{ color: #2c3e50; }}
        table {{ border-collapse: collapse; width: 100%; margin: 15px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #4CAF50; color: white; }}
        code {{ background-color: #f4f4f4; padding: 2px 5px; border-radius: 3px; }}
        img {{ max-width: 100%; height: auto; }}
    </style>
</head>
<body>
    <div class="email-container">
        
        <div class="content">
            {content_html}
        </div>
        
        <div class="signature">
            <p>Best regards,<br>
            <strong>PathoGPT</strong><br>
            <em>AI-Powered Pathology Assistant</em></p>
        </div>
    </div>
</body>
</html>
"""
    
    return subject, html_body

class EmailSender:
    def __init__(self):
        """Initialize email configuration from environment variables."""
        self.smtp_server = os.getenv("SMTP_SERVER", "smtp.gmail.com")
        self.smtp_port = int(os.getenv("SMTP_PORT", "587"))
        self.sender_email = os.getenv("SENDER_EMAIL")
        self.sender_password = os.getenv("SENDER_PASSWORD")
        
        if not self.sender_email or not self.sender_password:
            logger.warning("Email credentials not configured. Set SENDER_EMAIL and SENDER_PASSWORD environment variables.")
    
    def send_email(self, recipient_email: str, subject: str, body: str, body_type: str = "html", attachment_path: str = "none") -> dict:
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
            
            if attachment_path and os.path.exists(attachment_path):
                filename = os.path.basename(attachment_path)
                
                with open(attachment_path, 'rb') as f:
                    file_data = f.read()
                
                # Create MIME attachment
                part = MIMEBase('application', 'octet-stream')
                part.set_payload(file_data)
                encoders.encode_base64(part)
                part.add_header(
                    'Content-Disposition',
                    f'attachment; filename= {filename}'
                )
                message.attach(part)
                
                logger.info(f"Attached file: {filename}")
            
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