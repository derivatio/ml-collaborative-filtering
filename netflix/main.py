import numpy as np
import kmeans
import common
import em # Not needed for this part

# import naive_em # Not needed for this part
# from matplotlib import pyplot as plt # Only needed if plotting

# Load the dataset
X = np.loadtxt("/Users/ahmetcolak/Documents/MITx Statistics And Data Science Micro Master/Machine Learning/Project 3 - Collaborative Filtering via Gaussian Mixtures/netflix/toy_data.txt")

# Define the range of K values and seeds to try
K_values = [1, 2, 3, 4]
seeds = [0, 1, 2, 3, 4]

# Dictionary to store the minimum cost found for each K
min_costs = {}

# Iterate through each value of K
for K in K_values:
    current_min_cost_for_K = float('inf')
    best_mixture_for_K = None
    best_post_for_K = None
    best_seed_for_K = -1

    # print(f"--- Running K-Means for K={K} ---") # Debug print

    # Iterate through each seed for initialization
    for seed in seeds:
        # Initialize the mixture model using the current K and seed
        mixture, post = common.init(X, K, seed)

        # Run the K-means algorithm
        # The initial mixture and post from common.init are used as the starting point
        # kmeans.run updates them iteratively until convergence
        final_mixture, final_post, current_cost = kmeans.run(X, mixture, post)

        # print(f"  Seed {seed}: Cost = {current_cost:.4f}") # Debug print

        # Check if the cost for this run is lower than the minimum found so far for this K
        if current_cost < current_min_cost_for_K:
            current_min_cost_for_K = current_cost
            best_mixture_for_K = final_mixture
            best_post_for_K = final_post
            best_seed_for_K = seed

    # Store the overall minimum cost found for this K
    min_costs[K] = current_min_cost_for_K
    # print(f"Best cost for K={K} is {current_min_cost_for_K:.4f} (found with seed {best_seed_for_K})") # Debug print
    # print("-" * 20) # Debug print

    # Optional: Plot the best result for this K
    # title = f"K-Means (Best for K={K}, Seed={best_seed_for_K}, Cost={current_min_cost_for_K:.2f})"
    # common.plot(X, best_mixture_for_K, best_post_for_K, title)
    # plt.show() # Or plt.savefig(...)

# Report the lowest costs found for each K
# print("\nFinal Minimum Costs:")
# for K in K_values:
#     print(f"Cost | K={K} = {min_costs[K]:.4f}")

# Format the output for the boxes
cost_k1 = print(f"{min_costs[1]:.4f}")
cost_k2 = print(f"{min_costs[2]:.4f}")
cost_k3 = print(f"{min_costs[3]:.4f}")
cost_k4 = print(f"{min_costs[4]:.4f}")

#------------------------------------------------------------------
#------------------------------PART 2------------------------------
#------------------------------------------------------------------

print("\nPART 2: EM Algorithm")
print("-" * 20)

# Dictionary to store EM results
em_results = {}

# Try K = 1,2,3,4
for K in range(1, 5):
    max_likelihood = float('-inf')
    best_mixture = None
    best_post = None
    
    # Try different seeds
    for seed in range(5):
        # Initialize
        mixture, post = common.init(X, K, seed)
        
        # Run EM
        final_mixture, final_post, log_likelihood = em.run(X, mixture, post)
        
        # Update best result if current likelihood is higher
        if log_likelihood > max_likelihood:
            max_likelihood = log_likelihood
            best_mixture = final_mixture
            best_post = final_post
    
    # Store best result for this K
    em_results[K] = (best_mixture, max_likelihood)
    
    # Plot the best result for this K
    title = f'EM clustering with K={K}, Log-likelihood={max_likelihood:.4f}'
    common.plot(X, best_mixture, best_post, title)

# Print the highest log-likelihood for each K
for K in range(1, 5):
    print(f'Log-likelihood|K={K} = {em_results[K][1]:.4f}')

# Dictionary to store BIC scores
bic_scores = {}
best_k = None
best_bic = float('-inf')

# Calculate BIC for each K
for K in range(1, 5):
    mixture, log_likelihood = em_results[K]
    bic_score = common.bic(X, mixture, log_likelihood)
    bic_scores[K] = bic_score
    
    # Update best K if current BIC is higher
    if bic_score > best_bic:
        best_bic = bic_score
        best_k = K

print("\nBIC Scores:")
for K in range(1, 5):
    print(f'BIC|K={K} = {bic_scores[K]:.4f}')

print(f"\nBest K = {best_k}")
print(f"Best BIC = {best_bic:.4f}")
