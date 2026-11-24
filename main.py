import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():
    parser = argparse.ArgumentParser(description="Pipeline Machine Learning Adult")

    parser.add_argument(
        "--data", default="adult.data", help="Chemin du fichier de donnees"
    )

    parser.add_argument(
        "--model", default="models/adult_model.pkl", help="Chemin du modele sauvegarde"
    )

    args = parser.parse_args()

    print("1. Preparation des donnees...")
    X_train, X_test, y_train, y_test = prepare_data(args.data)

    print("2. Entrainement du modele...")
    model = train_model(X_train, y_train)

    print("3. Evaluation du modele...")
    evaluate_model(model, X_test, y_test)

    print("4. Sauvegarde du modele...")
    save_model(model, args.model)

    print("5. Chargement du modele...")
    load_model(args.model)

    print("Modele charge avec succes !")
    print("Pipeline termine !")


if __name__ == "__main__":
    main()
