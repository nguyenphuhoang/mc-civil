"""Run tests, the numerical reference checks and the full Chapter 4 example."""
from pathlib import Path
import subprocess, sys
root=Path(__file__).resolve().parents[1]
for f in ('scripts/verify_release.py','scripts/verify_workbook.py','scripts/cylinder_qc.py','scripts/column_form.py','code/ch04_worked_example.py'):
    subprocess.run([sys.executable,'-B','-W','error::SyntaxWarning',f],check=True,cwd=root)
print("PASS full companion gate")
