# Category-1 code snapshot

The code base exactly as it stood at the end of Category 1 (sync_paper.md section 1), i.e. the
code that produced every number in results/journal/category1/. It was never committed, so it
is kept here. Only the files that Category 2 changed are stored; to run it, overlay them on
the simulation/ folder of this branch:

    cp -r simulation /tmp/cat1 && cp -r results/journal/category1/code/* /tmp/cat1/
    cd /tmp/cat1 && python -m pytest tests && python run_experiments.py --sweep cases --out /tmp/cat1_out

Verified: static seed 0 and static sigma=0.5 seed 3 reproduce runs.csv bit-for-bit.
(run_experiments.py: Category-1 summary columns and sweeps; the runner logic is that of
Category 2, which only labels levels differently.)
