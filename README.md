Overview

This project implements a privacy-preserving federated learning framework using CKKS homomorphic encryption. The system enables multiple clients to collaboratively train machine learning models without sharing raw data.

To reduce communication overhead, the framework integrates Top-k gradient sparsification, quantization, and adaptive segmentation before encrypted aggregation.

Features

Federated Learning architecture with multiple clients

CKKS homomorphic encryption for secure gradient aggregation

Gradient compression using Top-k sparsification and quantization

Adaptive segmentation to fit gradients into CKKS ciphertext slots

Protection against Deep Leakage from Gradients (DLG) attacks

Technologies Used

Python

PyTorch

TenSEAL (CKKS Homomorphic Encryption)

NumPy

Matplotlib

Applications

Privacy-preserving machine learning

Healthcare data collaboration

Secure financial analytics

Distributed AI systems
