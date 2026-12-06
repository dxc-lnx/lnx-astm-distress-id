#!/bin/bash
#!/bin/bash

# find the PID of make train
PID=$(pgrep -u "dxcheng" -f "make train" | head -n 1)

if [ -z "$PID" ]; then
    echo "Process not found"
    exit 1
fi

echo "Monitoring PID $PID..."

while kill -0 "$PID" 2>/dev/null; do
    sleep 60
done

MESSAGE="The training on S60"

curl -f -X POST https://ecc-ce.csuchico.edu/PotholeRMS/public/api/newsletter-email \
  -H "Content-Type: application/json" \
  -d "$(jq -n \
        --arg to "dxcheng@csuchico.edu" \
        --arg subject "$MESSAGE" \
        --arg body "$MESSAGE completed successfully" \
        '{to: $to, subject: $subject, body: $body}')"
