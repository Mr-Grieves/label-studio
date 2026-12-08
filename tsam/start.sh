#!/bin/bash

# Execute the gunicorn command directly, so Ctrl-C and `docker stop` reach it. pyconvert needs no
# display: the image sets QT_QPA_PLATFORM=offscreen.
exec gunicorn --bind :${PORT:-9090} --workers ${WORKERS:-1} --threads ${THREADS:-4} --timeout 0 --pythonpath '/app' tsam.main:app
