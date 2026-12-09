"""
Extensions to the main model, each a subclass of strategies.World that changes one step
and adds one kind of real-world detail. Each module states, in its docstring, which step it
overrides, which levers of the grammar it adds, and which question it answers.

    credit      co-authorship and how evaluators credit it          (score, write, learn)
    window      evaluation over several years, as in the Rule of Five (score)
    review      supply that comes at the cost of careful reviewing     (judge_sd)
    grants      funders as evaluators, and grant review as a commons  (write, score, learn)
    careers     hiring and exit instead of, or as well as, copying    (learn)

    python -m extensions.run      # every extension's experiment; results/ext_*.csv
"""
