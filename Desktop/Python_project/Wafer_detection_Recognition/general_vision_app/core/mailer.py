import smtplib
import logging
from email.message import EmailMessage
import mimetypes

class EmailAlerter:
    """Secure background SMTP email dispatcher passing physical screenshot proofs."""
    
    def __init__(self):
        self.enabled = False
        self.smtp_server = "smtp.gmail.com"
        self.smtp_port = 587
        self.sender = ""
        self.password = ""
        self.recipient = ""

    def send_alert(self, subject: str, message: str, attachment_path: str = None) -> bool:
        if not self.enabled or not self.sender or not self.recipient:
            return False
            
        try:
            msg = EmailMessage()
            msg.set_content(message)
            msg["Subject"] = subject
            msg["From"] = self.sender
            msg["To"] = self.recipient
            
            if attachment_path:
                ctype, _ = mimetypes.guess_type(attachment_path)
                maintype, subtype = (ctype or "application/octet-stream").split("/", 1)
                with open(attachment_path, "rb") as f:
                    msg.add_attachment(f.read(), maintype=maintype, subtype=subtype, filename="motion_alert.png")
                    
            server = smtplib.SMTP(self.smtp_server, self.smtp_port)
            server.starttls()
            server.login(self.sender, self.password)
            server.send_message(msg)
            server.quit()
            logging.info(f"Email alert safely dispatched to {self.recipient}")
            return True
            
        except Exception as e:
            logging.error(f"Failed to transmit email: {e}")
            return False
