"""Run every extension's experiment and save results/ext_<name>.csv."""

from extensions import credit, window, review, grants, careers

if __name__ == "__main__":
    for name, module in (("credit", credit), ("window", window), ("review", review),
                         ("grants", grants), ("careers", careers)):
        df = module.experiment()
        df.drop(columns="case").to_csv(f"results/ext_{name}.csv", index=False)
        print(name, len(df), "cases")
