"""Compare manifest against actual collection and passing outcomes, including teardown."""
from pathlib import Path
import json
import sys
import pytest

class Verification:
    def __init__(self):
        self.collected=[]
        self.passed=[]
        self.bad=[]
    def pytest_collection_finish(self, session):
        self.collected=[item.nodeid for item in session.items]
    def pytest_deselected(self,items):
        self.bad.extend(item.nodeid for item in items)
    def pytest_runtest_logreport(self,report):
        if not report.passed or hasattr(report,'wasxfail'):
            self.bad.append(report.nodeid)
        elif report.when=='call':
            self.passed.append(report.nodeid)

def main():
    spec=json.loads(Path('tests/test_manifest.json').read_text(encoding='utf8'))
    expected=sorted(spec['node_ids'])
    if not expected or len(set(expected))!=len(expected) or len(expected)!=spec['expected_count']:
        raise SystemExit('Empty, duplicate or incomplete manifest')
    from mc_civil import __version__
    if __version__!=spec['package_version']:
        raise SystemExit('Package/manifest version mismatch')
    check=Verification()
    rc=pytest.main(['tests','-q','--tb=short','-p','no:cacheprovider','-W','error::SyntaxWarning'],plugins=[check])
    status=not rc and not check.bad and sorted(check.collected)==expected and sorted(check.passed)==expected
    payload=dict(version=__version__,expected=expected,collected=check.collected,passed=check.passed,
                 rejected=check.bad,pytest_exit=int(rc),verified=status)
    Path('verification.json').write_text(json.dumps(payload,indent=2)+'\n',encoding='utf8')
    if not status:
        print('Check selection, setup, call and teardown in verification.json',file=sys.stderr)
        return 1
    print(f'Verified {len(check.passed)}/{len(expected)} manifest checks.')
    return 0
if __name__=='__main__':
    sys.exit(main())

