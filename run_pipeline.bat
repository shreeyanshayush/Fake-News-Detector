@echo off
REM Wrapper for Windows Task Scheduler. Sets the working directory to this
REM script's location so run_pipeline.py finds the database, .env, etc.
REM regardless of what directory Task Scheduler launches from.

cd /d "%~dp0"
python run_pipeline.py --top-headlines --country us
