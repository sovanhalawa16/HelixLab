"""Jalankan benchmark Random Forest tujuh konfigurasi dari terminal."""
from src.train import train

if __name__ == "__main__":
    print("Menjalankan benchmark penelitian...\n")
    res = train()
    split = res["split"]
    print(
        "Split: %d train / %d test (random_state=%d, test_size=%.2f)\n"
        % (
            split["n_train"], split["n_test"], split["random_state"],
            split["test_size"],
        )
    )
    print("Konfigurasi                 Accuracy CV  Macro F1 CV  Std Dev     Runtime")
    for candidate in res["candidate_results"]:
        print(
            "%-27s %11.4f  %11.4f  %8.4f  %7.2fs"
            % (
                candidate["name"], candidate["accuracy_mean"],
                candidate["f1_macro_mean"], candidate["f1_macro_std"],
                candidate["cv_runtime_s"],
            )
        )

    metrics = res["metrics"]
    print("\nModel terbaik: %s" % res["best_configuration"]["name"])
    print("Evaluasi held-out test (%d sampel):" % metrics["n_test"])
    print("  Accuracy       : %.4f" % metrics["accuracy"])
    print("  Precision macro: %.4f" % metrics["precision_macro"])
    print("  Recall macro   : %.4f" % metrics["recall_macro"])
    print("  F1 macro       : %.4f" % metrics["f1_macro"])
    print("\nExperiment #%d tersimpan. Jalankan: python app.py" % res["experiment_id"])