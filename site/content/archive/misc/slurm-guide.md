---
url: /blog/misc/slurm-guide/
title: Running and Monitoring Jobs with Slurm
content_lang: en
date: '2026-06-11T09:11:12.214Z'
author: Nan Lin
draft: false
tags:
- Slurm
categories:
- misc
show_toc: true
aliases:
- /posts/slurm-guide/
- /en/posts/slurm-guide/
abbrlink: slurm-guide
description: Slurm allocates resources to jobs and launches work on the allocated nodes.
---

Slurm allocates resources to jobs and launches work on the allocated nodes. A partition groups eligible nodes. Your cluster determines its partition names, limits, and GPU request syntax.

## An interactive allocation

```sh
srun -p GPU --gres=gpu:1 -c 4 --mem=20G --pty bash
```

This asks for a shell on the example GPU partition with one GPU, four CPUs per task, and 20 GB of node memory. The memory request concerns host RAM. Slurm and the runtime can renumber the allocated GPU inside the job.

```sh
echo "$CUDA_VISIBLE_DEVICES"
python your_script.py
exit
```

Leaving the shell ends this interactive job. Use a batch script for work that should continue after disconnecting.

## Submit a batch script

Save the following as `example.sh`. Place scheduler directives before executable shell statements. The job ID replaces `%j` in the log filenames.

```sh
#!/bin/bash
#SBATCH --job-name=my_job
#SBATCH -p GPU
#SBATCH --gres=gpu:1
#SBATCH -c 20
#SBATCH --mem=50G
#SBATCH --time=48:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#SBATCH --export=ALL

set -e
echo "Job started"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Current directory: $(pwd)"
echo "Start time: $(date)"

# source ~/.bashrc
# conda activate your_env_name

python your_script.py

echo "Job finished"
echo "End time: $(date)"
```

Submit it with `sbatch example.sh`. Submission returns a job ID. Execution begins when the scheduler can allocate the requested resources. Activate the required software environment inside the script when necessary.

## Inspect and cancel

```sh
squeue -u "$USER"
scontrol show job JOB_ID
sacct -j JOB_ID --format=JobID,State,Elapsed,ExitCode
```

Replace `JOB_ID` with the submitted number. Check the pending reason, assigned nodes, and log files. Accounting records depend on the cluster configuration. To cancel one of your jobs, use `scancel JOB_ID`.

The [sbatch manual](https://slurm.schedmd.com/sbatch.html) lists resource and output options.

## Related reading

- [A practical Slurm guide](https://zhuanlan.zhihu.com/p/1900465941864748441) (in Chinese)
