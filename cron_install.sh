#!/bin/bash
# Install the arXiv Research Agent cron job.
# Run with: sudo bash cron_install.sh
# Or set ANTHROPIC_API_KEY inline (see below).

set -euo pipefail

CRON_FILE="/etc/cron.d/arxiv-research-agent"
PYTHON="/opt/conda/bin/python3"
SCRIPT="/nas/etc/research_agent/main.py"
LOG="/nas/etc/research_agent/output/cron.log"

cat > "$CRON_FILE" <<'EOF'
# arXiv Research Agent — weekdays at 08:00 local time
# Ensure ANTHROPIC_API_KEY (or OPENAI_API_KEY) is set in /etc/environment
# or hard-code it in the line below (replace the variable reference).
SHELL=/bin/bash
PATH=/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/sbin:/bin:/usr/sbin:/usr/bin

0 8 * * 1-5 root ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY} /opt/conda/bin/python3 /nas/etc/research_agent/main.py >> /nas/etc/research_agent/output/cron.log 2>&1
EOF

chmod 644 "$CRON_FILE"
echo "Cron job installed at $CRON_FILE"
echo "Verify with: cat $CRON_FILE"
echo ""
echo "NOTE: Set ANTHROPIC_API_KEY in /etc/environment or replace the variable"
echo "      reference in $CRON_FILE with the actual key value."
