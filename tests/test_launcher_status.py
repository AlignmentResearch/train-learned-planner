import subprocess

import pytest
import yaml

from cleanba.launcher import FlamingoRun, create_jobs


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("first_status", [0, 7])
def test_multi_run_job_reports_failure_without_skipping_other_runs(parallel, first_status):
    run = FlamingoRun(
        commands=[
            ["bash", "-c", f'echo "$WANDB_JOB_NAME"; exit {first_status}'],
            ["bash", "-c", 'echo "$WANDB_JOB_NAME"'],
        ],
        CONTAINER_TAG="test",
        COMMIT_HASH="test",
        parallel=parallel,
        job_names=["first-run", "second-run"],
    )
    jobs, _ = create_jobs(1, [run], group="fixture")
    command = yaml.safe_load(jobs[0])["spec"]["template"]["spec"]["containers"][0]["command"]
    # Run the generated workload without the pod's checkout and provisioning steps.
    workload = command[-1].strip().splitlines()[-1]
    result = subprocess.run(command[:2] + [workload], capture_output=True, text=True, check=False)

    assert sorted(result.stdout.splitlines()) == ["first-run", "second-run"]
    assert result.returncode == first_status
    if first_status:
        assert "Run first-run failed (exit 7)" in result.stderr
