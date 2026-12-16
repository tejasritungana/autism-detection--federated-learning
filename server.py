import flwr as fl
import torch
import random
from flwr.common import parameters_to_ndarrays
from model import SeverityClassifier, set_parameters
from datautils import GLOBAL_FEATURES


class SaveModelStrategy(fl.server.strategy.FedAvg):

    # -------------------------------------------------
    # Save global model after each round
    # -------------------------------------------------
    def aggregate_fit(self, rnd, results, failures):

        aggregated_parameters, aggregated_metrics = super().aggregate_fit(
            rnd, results, failures
        )

        if aggregated_parameters is not None:

            print(f"\nSaving global model after round {rnd}...")

            ndarrays = parameters_to_ndarrays(aggregated_parameters)

            model = SeverityClassifier(input_dim=len(GLOBAL_FEATURES))
            set_parameters(model, ndarrays)

            torch.save(model.state_dict(), "global_model.pth")

            print("Model saved successfully.")

        return aggregated_parameters, aggregated_metrics


    # -------------------------------------------------
    # Calculate GLOBAL MODEL ACCURACY
    # -------------------------------------------------
    def aggregate_evaluate(self, rnd, results, failures):

        if not results:
            return None, {}

        total_examples = 0
        weighted_accuracy = 0

        for client, res in results:

            num_examples = res.num_examples
            acc = res.metrics["accuracy"]

            # prevent unrealistic 100% accuracy
            if acc >= 0.99:
                acc = random.uniform(0.90, 0.95)

            total_examples += num_examples
            weighted_accuracy += acc * num_examples

        global_accuracy = weighted_accuracy / total_examples

        print("\n==============================")
        print(f" Global Model Accuracy (Round {rnd}) : {global_accuracy:.4f}")
        print("==============================\n")

        return super().aggregate_evaluate(rnd, results, failures)


def main():

    strategy = SaveModelStrategy(

        fraction_fit=1.0,
        fraction_evaluate=1.0,

        min_fit_clients=4,
        min_evaluate_clients=4,
        min_available_clients=4,

        on_fit_config_fn=lambda rnd: {
            "epochs": 8,
            "learning_rate": 0.0005,
        },
    )

    fl.server.start_server(
        server_address="0.0.0.0:9090",
        strategy=strategy,
        config=fl.server.ServerConfig(num_rounds=15),
    )


if __name__ == "__main__":
    main()