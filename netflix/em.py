"""Mixture model for matrix completion"""
from typing import Tuple
import numpy as np
from scipy.special import logsumexp
from common import GaussianMixture

def estep_2(X: np.ndarray, mixture: GaussianMixture) -> Tuple[np.ndarray, float]:
    """E-step: Softly assigns each datapoint to a gaussian component"""
    n, d = X.shape
    K = len(mixture.mu)
    
    post = np.zeros((n, K))
    
    # For each point and component, compute log probability
    for i in range(n):
        mask = (X[i, :] != 0)  # observed features for point i
        n_obs = np.sum(mask)   # number of observed features
        
        for k in range(K):
            # Only compute for observed features
            diff = X[i, mask] - mixture.mu[k, mask]
            log_p = np.log(mixture.p[k])
            log_p -= n_obs/2 * np.log(2 * np.pi * mixture.var[k])
            log_p -= np.sum(diff ** 2) / (2 * mixture.var[k])
            post[i, k] = log_p
    
    # Use logsumexp to avoid numerical underflow
    log_likelihood = np.sum(logsumexp(post, axis=1))
    
    # Exponentiate and normalize
    post = np.exp(post - logsumexp(post, axis=1, keepdims=True))
    
    return post, log_likelihood

def estep(X: np.ndarray, mixture: GaussianMixture) -> Tuple[np.ndarray, float]:
    """E-step: Softly assigns each datapoint to a gaussian component

    Args:
        X: (n, d) array holding the data
        mixture: the current gaussian mixture

    Returns:
        np.ndarray: (n, K) array holding the soft counts
            for all components for all examples
        float: log-likelihood of the assignment
    """
    n, d = X.shape
    K = len(mixture.mu)
    
    # Initialize the soft counts matrix
    post = np.zeros((n, K))
    
    # Calculate the probability of each point under each Gaussian component
    for k in range(K):
        # Extract parameters for current component
        mu_k = mixture.mu[k]
        var_k = mixture.var[k]
        p_k = mixture.p[k]
        
        # Calculate Gaussian probability for all points
        diff = X - mu_k
        exp_term = -0.5 * np.sum(diff ** 2, axis=1) / var_k
        norm_const = (2 * np.pi * var_k) ** (d/2)
        post[:, k] = p_k * np.exp(exp_term) / norm_const
    
    # Normalize the probabilities
    log_likelihood = np.sum(np.log(np.sum(post, axis=1)))
    post = post / np.sum(post, axis=1, keepdims=True)
    
    return post, log_likelihood


def mstep_2(X: np.ndarray, post: np.ndarray, mixture: GaussianMixture,
          min_variance: float = .25) -> GaussianMixture:
    """M-step: Updates the gaussian mixture by maximizing the log-likelihood
    of the weighted dataset"""
    n, d = X.shape
    K = post.shape[1]

    # Initialize new parameters
    mu = mixture.mu.copy()  # Start with previous means
    var = np.full(K, min_variance)
    p = np.zeros(K)

    # Update parameters for each component
    for k in range(K):
        # Update mixing coefficient
        p[k] = np.sum(post[:, k]) / n
        
        # Update mean for observed features
        for j in range(d):
            mask = (X[:, j] != 0)
            if np.sum(mask) > 0:
                mu[k, j] = np.sum(post[mask, k] * X[mask, j]) / np.sum(post[mask, k])
            else:
                # Keep the previous mean for unobserved features
                mu[k, j] = mixture.mu[k, j]

    return GaussianMixture(mu, var, p)

def mstep(X: np.ndarray, post: np.ndarray) -> GaussianMixture:
    """M-step: Updates the gaussian mixture by maximizing the log-likelihood
    of the weighted dataset

    Args:
        X: (n, d) array holding the data
        post: (n, K) array holding the soft counts
            for all components for all examples

    Returns:
        GaussianMixture: the new gaussian mixture
    """
    n, d = X.shape
    K = post.shape[1]
    
    # Initialize parameters
    mu = np.zeros((K, d))
    var = np.zeros(K)
    p = np.zeros(K)
    
    # Calculate new parameters for each component
    for k in range(K):
        # Calculate n_k (sum of soft counts for component k)
        n_k = np.sum(post[:, k])
        
        # Update mixing coefficient (p)
        p[k] = n_k / n
        
        # Update mean (mu)
        mu[k] = np.sum(post[:, k].reshape(-1, 1) * X, axis=0) / n_k
        
        # Update variance (var)
        diff = X - mu[k]
        var[k] = np.sum(post[:, k] * np.sum(diff ** 2, axis=1)) / (n_k * d)
    
    return GaussianMixture(mu, var, p)

def run(X: np.ndarray, mixture: GaussianMixture,
        post: np.ndarray) -> Tuple[GaussianMixture, np.ndarray, float]:
    """Runs the mixture model

    Args:
        X: (n, d) array holding the data
        post: (n, K) array holding the soft counts
            for all components for all examples

    Returns:
        GaussianMixture: the new gaussian mixture
        np.ndarray: (n, K) array holding the soft counts
            for all components for all examples
        float: log-likelihood of the current assignment
    """
    prev_likelihood = None
    likelihood = None
    
    while True:
        # E-step: Update posterior probabilities
        post, likelihood = estep(X, mixture)
        
        # Check for convergence
        if prev_likelihood is not None and abs(likelihood - prev_likelihood) < 1e-6 * abs(prev_likelihood):
            break
            
        # M-step: Update the mixture parameters
        mixture = mstep(X, post)
        prev_likelihood = likelihood
    
    return mixture, post, likelihood



def fill_matrix(X: np.ndarray, mixture: GaussianMixture) -> np.ndarray:
    """Fills an incomplete matrix according to a mixture model

    Args:
        X: (n, d) array of incomplete data (incomplete entries =0)
        mixture: a mixture of gaussians

    Returns
        np.ndarray: a (n, d) array with completed data
    """
    n, d = X.shape
    K = len(mixture.mu)
    
    # Create a copy of X to store the completed matrix
    X_filled = X.copy()
    
    # Get the posterior probabilities for each point
    post, _ = estep(X, mixture)
    
    # For each data point
    for i in range(n):
        # Find missing entries
        missing = (X[i, :] == 0)
        
        if np.any(missing):
            # Calculate weighted average of means for missing values
            weighted_means = np.zeros(d)
            for k in range(K):
                weighted_means += post[i, k] * mixture.mu[k]
            
            # Fill in missing values with weighted means
            X_filled[i, missing] = weighted_means[missing]
    
    return X_filled

def run(X: np.ndarray, mixture: GaussianMixture,
        post: np.ndarray) -> Tuple[GaussianMixture, np.ndarray, float]:
    """Runs the mixture model

    Args:
        X: (n, d) array holding the data
        post: (n, K) array holding the soft counts
            for all components for all examples

    Returns:
        GaussianMixture: the new gaussian mixture
        np.ndarray: (n, K) array holding the soft counts
            for all components for all examples
        float: log-likelihood of the current assignment
    """
    raise NotImplementedError
