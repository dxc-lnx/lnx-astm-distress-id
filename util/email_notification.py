import subprocess
import json
import sys

def send_email(to: str, subject: str, body: str, cc ='', bcc='') -> None:

    # Properly format the curl command with token interpolation
    # Note: The recipient is determined by the token (email used to generate it)
    json_data = json.dumps({
        "to": to,
        "subject": subject,
        "body": body,
        "cc": cc,
        "bcc": bcc
    })
    
    cmd = [
        "curl",
        "-s",  # Silent mode
        "-w", "\nHTTP_CODE:%{http_code}\n",  # Get HTTP status code
        "-X", "POST",
        "https://ecc-ce.csuchico.edu/PotholeRMS/public/api/nl-email",
        "-H", "Content-Type: application/json",
        "-d", json_data
    ]
    
    result = subprocess.run(
        cmd,
        check=False,  # Don't fail on HTTP errors, we'll check manually
        capture_output=True,
        text=True
    )
    
    # Extract HTTP status code from output
    output_lines = result.stdout.strip().split('\n')
    http_code = None
    response_body = result.stdout
    
    for i, line in enumerate(output_lines):
        if line.startswith("HTTP_CODE:"):
            http_code = line.split(":")[1]
            # Response body is everything before this line
            response_body = '\n'.join(output_lines[:i]).strip()
            break
    
    # Check for HTTP errors (201 is also success for email sending)
    if http_code and http_code not in ("200", "201"):
        error_msg = f"API returned HTTP {http_code}"
        if response_body and (response_body.startswith("<!DOCTYPE") or response_body.startswith("<html")):
            error_msg += " (HTML error page returned)"
        raise ValueError(f"{error_msg}. Response: {response_body[:300] if response_body else 'No response'}...")
    
    if result.returncode != 0:
        raise subprocess.CalledProcessError(
            result.returncode, cmd, result.stdout, result.stderr
        )
    
    return response_body

def main():

    try:
        email = "dxcheng@csuchico.edu"      
        subject = "Email Test"
        body = "This is an <strong>email</strong> test.<p>This is a <em>new line</em>.</p>"
        cc=""
        bcc=""
        print(f"Sending email with subject: {subject}...")
        send_email(email, subject, body, cc, bcc)
        print("Email sent successfully!")
        
    except subprocess.CalledProcessError as e:
        print(f"API call failed: {e}", file=sys.stderr)
        print(f"Error output: {e.stderr}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()