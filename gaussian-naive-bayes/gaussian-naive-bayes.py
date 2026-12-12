import math

def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    """
    Returns a predicted class label for every test sample.
    """
    # Write code here
    n_samples = len(y_train)
    eps = 1e-9

    # Group training rows by class while preserving first-seen class order
    class_rows = {}
    for x, y in zip(X_train, y_train):
        class_rows.setdefault(y, []).append(x)

    # Compute class prior, mean, and population variance per feature
    model_params = {}
    for c, rows in class_rows.items():
        n_c = len(rows)
        n_features = len(rows[0])
        prior = n_c / n_samples

        means = [
            sum(row[j] for row in rows) / n_c
            for j in range(n_features)
        ]
        variances = [
            sum((row[j] - means[j]) ** 2 for row in rows) / n_c + eps
            for j in range(n_features)
        ]

        model_params[c] = (math.log(prior), means, variances)

    # Predict the class with the highest log posterior for each test sample
    predictions = []
    for x in X_test:
        best_class = None
        best_log_posterior = float("-inf")

        for c, (log_prior, means, variances) in model_params.items():
            log_likelihood = 0.0
            for x_j, mean_j, var_j in zip(x, means, variances):
                log_likelihood += -0.5 * math.log(2.0 * math.pi * var_j) - (
                    ((x_j - mean_j) ** 2) / (2.0 * var_j)
                )

            log_posterior = log_prior + log_likelihood
            if log_posterior > best_log_posterior:
                best_log_posterior = log_posterior
                best_class = int(c)

        predictions.append(best_class)

    return predictions
    pass