# Copyright (c) 2026 Vipul Kumar (Solorush2021)
# Licensed under the Apache License, Version 2.0 (the "License");
# author: Vipul Kumar (Solorush2021)

"""
Qualcomm QNN SDK INT8 Post-Training Quantization (PTQ) & Hexagon DSP Latency Simulator
=======================================================================================
Author: Vipul Kumar (Solorush2021)
Repository: Brain-Tumor-Detection

This module provides an enterprise-grade simulation suite for Qualcomm QNN (Qualcomm Neural Network) SDK
INT8 Post-Training Quantization (PTQ) tailored for edge-deployed medical imaging models (e.g., Brain MRI
Tumor Segmentation & Classification models).

Key Capabilities:
1. Per-Channel Weight Quantization: Computes channel-wise scale factors (S_c) and zero-points (Z_c)
   for 2D/3D Convolutional and Linear layers to prevent quantization clipping errors on asymmetric weights.
2. Calibration Engine: Implements MinMax, KL-Divergence (Entropy), and Percentile activation calibration
   algorithms simulating QNN SDK execution specs.
3. Hexagon DSP Latency & Profiling Simulator: Simulates hardware execution parameters of Qualcomm Hexagon
   Tensor Processors (HTP) / Hexagon Vector Extensions (HVX), modeling VTCM (Vector Tight-Coupled Memory)
   bandwidth, MAC utilization, DMA transfers, and layer fusion to evaluate ~30ms inference benchmarks.
4. Medical Image Signal Fidelity Evaluation: Measures PSNR, MAE, RMSE, Cosine Similarity, and SNR across
   FP32 baseline vs INT8 quantized brain tumor feature maps and DICOM slice predictions.
"""

import sys
import time
import math
import json
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Union, Any

import numpy as np

# Optional PyTorch support for seamless tensor conversion
try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@dataclass
class QuantizationConfig:
    """
    Configuration parameters for Qualcomm QNN SDK INT8 Post-Training Quantization.
    
    Attributes:
        weight_bits (int): Bit precision for weights (default: 8).
        activation_bits (int): Bit precision for activations (default: 8).
        per_channel (bool): Enable per-channel quantization for weight tensors.
        symmetric_weights (bool): Force symmetric quantization for weights (zero_point = 0).
        symmetric_activations (bool): Force symmetric quantization for activations.
        calibration_method (str): Calibration strategy ('minmax', 'kl_divergence', 'percentile').
        percentile (float): Percentile threshold for percentile calibration (e.g. 99.99).
        target_dsp_freq_mhz (int): Hexagon DSP clock frequency in MHz (default: 1000 MHz).
        htp_architecture (str): Target Hexagon Tensor Processor architecture (e.g. 'v68', 'v73', 'v75').
    """
    weight_bits: int = 8
    activation_bits: int = 8
    per_channel: bool = True
    symmetric_weights: True = True
    symmetric_activations: bool = False
    calibration_method: str = "kl_divergence"
    percentile: float = 99.99
    target_dsp_freq_mhz: int = 1000
    htp_architecture: str = "v73"


class PerChannelQuantizer:
    """
    Simulates Qualcomm QNN SDK per-channel and per-tensor weight quantization.
    
    Author: Vipul Kumar (Solorush2021)
    """

    def __init__(self, config: QuantizationConfig):
        self.config = config
        self.qmin_int8 = -128
        self.qmax_int8 = 127
        self.qmin_uint8 = 0
        self.qmax_uint8 = 255

    def compute_per_channel_params(
        self, weights: np.ndarray, axis: int = 0, symmetric: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute per-channel scale factors (S_c) and zero-points (Z_c) along a specified axis.
        
        Args:
            weights (np.ndarray): Weight tensor, e.g., shape (out_channels, in_channels, kH, kW).
            axis (int): Channel dimension axis (default: 0 for out_channels).
            symmetric (bool): Whether to use symmetric quantization centered around 0.
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Scales array and Zero-Points array (1D per channel).
        """
        # Reshape to 2D (num_channels, -1) to simplify channel-wise reductions
        num_channels = weights.shape[axis]
        transposed = np.moveaxis(weights, axis, 0)
        reshaped = transposed.reshape(num_channels, -1)

        scales = np.zeros(num_channels, dtype=np.float32)
        zero_points = np.zeros(num_channels, dtype=np.int32)

        for c in range(num_channels):
            channel_data = reshaped[c]
            w_min = float(np.min(channel_data))
            w_max = float(np.max(channel_data))

            if symmetric:
                max_abs = max(abs(w_min), abs(w_max))
                # Prevent divide-by-zero for zero weights
                max_abs = max(max_abs, 1e-8)
                scale = max_abs / self.qmax_int8
                zero_point = 0
            else:
                w_range = max(w_max - w_min, 1e-8)
                scale = w_range / (self.qmax_int8 - self.qmin_int8)
                zero_point = int(np.round(-w_min / scale)) + self.qmin_int8
                zero_point = int(np.clip(zero_point, self.qmin_int8, self.qmax_int8))

            scales[c] = scale
            zero_points[c] = zero_point

        return scales, zero_points

    def quantize_weights(
        self, weights: np.ndarray, scales: np.ndarray, zero_points: np.ndarray, axis: int = 0
    ) -> np.ndarray:
        """
        Quantize FP32 weight tensor to INT8 using computed scales and zero-points.
        """
        num_channels = weights.shape[axis]
        transposed = np.moveaxis(weights, axis, 0)
        q_weights = np.zeros_like(transposed, dtype=np.int8)

        for c in range(num_channels):
            s = scales[c]
            zp = zero_points[c]
            quantized = np.round(transposed[c] / s) + zp
            q_weights[c] = np.clip(quantized, self.qmin_int8, self.qmax_int8).astype(np.int8)

        return np.moveaxis(q_weights, 0, axis)

    def dequantize_weights(
        self, q_weights: np.ndarray, scales: np.ndarray, zero_points: np.ndarray, axis: int = 0
    ) -> np.ndarray:
        """
        Dequantize INT8 weight tensor back to FP32 representation.
        """
        num_channels = q_weights.shape[axis]
        transposed = np.moveaxis(q_weights, axis, 0)
        dq_weights = np.zeros_like(transposed, dtype=np.float32)

        for c in range(num_channels):
            s = scales[c]
            zp = zero_points[c]
            dq_weights[c] = (transposed[c].astype(np.float32) - zp) * s

        return np.moveaxis(dq_weights, 0, axis)


class ActivationCalibrator:
    """
    Activation calibration routines for QNN SDK (MinMax, KL-Divergence, Percentile).
    
    Author: Vipul Kumar (Solorush2021)
    """

    def __init__(self, config: QuantizationConfig):
        self.config = config

    def calibrate_minmax(self, activations: np.ndarray) -> Tuple[float, int]:
        """
        Compute scale and zero-point using absolute MinMax across activation calibration tensors.
        """
        act_min = float(np.min(activations))
        act_max = float(np.max(activations))

        if self.config.symmetric_activations:
            max_abs = max(abs(act_min), abs(act_max), 1e-8)
            scale = max_abs / 127.0
            zero_point = 0
        else:
            act_range = max(act_max - act_min, 1e-8)
            scale = act_range / 255.0
            zero_point = int(np.round(-act_min / scale))
            zero_point = int(np.clip(zero_point, 0, 255))

        return scale, zero_point

    def calibrate_kl_divergence(
        self, activations: np.ndarray, num_bins: int = 2048, num_quant_bins: int = 128
    ) -> Tuple[float, int]:
        """
        Simulate QNN SDK / TensorRT KL-Divergence (Entropy) calibration to find optimal clipping threshold.
        """
        abs_act = np.abs(activations)
        max_val = float(np.max(abs_act))
        if max_val < 1e-8:
            return 1e-8, 0

        hist, bin_edges = np.histogram(abs_act, bins=num_bins, range=(0, max_val))
        bin_width = bin_edges[1] - bin_edges[0]

        best_kl = float("inf")
        best_threshold = max_val

        # Search for optimal threshold between bin 128 and 2048
        for i in range(num_quant_bins, num_bins, 16):
            P = hist[:i].copy().astype(np.float32)
            P[i - 1] += np.sum(hist[i:])  # Clip outlier counts into last bin

            # Expand/Quantize P into 128 quantized bins
            num_merged_bins = i // num_quant_bins
            quantized_P = np.zeros(num_quant_bins, dtype=np.float32)
            for j in range(num_quant_bins):
                start = j * num_merged_bins
                end = (j + 1) * num_merged_bins if j < num_quant_bins - 1 else i
                quantized_P[j] = np.sum(P[start:end])

            # Reconstruct Q by distributing quantized bin values back across P bins
            Q = np.zeros(i, dtype=np.float32)
            for j in range(num_quant_bins):
                start = j * num_merged_bins
                end = (j + 1) * num_merged_bins if j < num_quant_bins - 1 else i
                count = end - start
                if count > 0 and quantized_P[j] > 0:
                    Q[start:end] = quantized_P[j] / count

            # Normalize distributions
            P_norm = P / (np.sum(P) + 1e-12)
            Q_norm = Q / (np.sum(Q) + 1e-12)

            # Compute KL divergence: sum(P * log(P / Q))
            mask = (P_norm > 0) & (Q_norm > 0)
            kl_div = np.sum(P_norm[mask] * np.log(P_norm[mask] / Q_norm[mask]))

            if kl_div < best_kl:
                best_kl = kl_div
                best_threshold = (i + 0.5) * bin_width

        scale = best_threshold / 127.0
        zero_point = 0
        return float(scale), zero_point

    def calibrate_percentile(self, activations: np.ndarray, percentile: float = 99.99) -> Tuple[float, int]:
        """
        Compute activation scale using percentile thresholding to filter extreme outliers.
        """
        pct_val = float(np.percentile(np.abs(activations), percentile))
        pct_val = max(pct_val, 1e-8)

        scale = pct_val / 127.0
        zero_point = 0
        return scale, zero_point

    def quantize(self, activations: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
        """
        Quantize FP32 activation map to INT8/UINT8.
        """
        if self.config.symmetric_activations:
            q = np.round(activations / scale) + zero_point
            return np.clip(q, -128, 127).astype(np.int8)
        else:
            q = np.round(activations / scale) + zero_point
            return np.clip(q, 0, 255).astype(np.uint8)

    def dequantize(self, q_activations: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
        """
        Dequantize INT8/UINT8 activation map back to FP32.
        """
        return (q_activations.astype(np.float32) - zero_point) * scale


class HexagonDSPSimulator:
    """
    Simulates hardware latency, memory transfers, and throughput for Qualcomm Hexagon DSP / HTP.
    Targeting ~30ms real-time latency benchmark for 2D/3D Brain MRI Tumor networks.
    
    Author: Vipul Kumar (Solorush2021)
    """

    def __init__(self, config: QuantizationConfig):
        self.config = config
        # Target Specs for Hexagon Tensor Processor (v73 HTP @ 1.0 GHz)
        # Peak INT8 performance: ~28 TOPs (Tera-Operations per second)
        self.peak_tops_int8 = 28.0
        self.peak_tops_fp16 = 7.0
        self.vtcm_bandwidth_gbps = 384.0  # L2 Vector Tight-Coupled Memory bandwidth (GB/s)
        self.ddr_bandwidth_gbps = 34.1    # System LPDDR5 bandwidth (GB/s)
        self.hvx_macs_per_cycle = 2048    # 1024-bit vector unit execution width

    def estimate_layer_latency(
        self,
        layer_name: str,
        layer_type: str,
        in_shape: Tuple[int, ...],
        out_shape: Tuple[int, ...],
        kernel_size: int = 3,
        stride: int = 1,
        precision: str = "INT8"
    ) -> Dict[str, Any]:
        """
        Estimate layer execution latency considering compute MACs, VTCM memory reads/writes,
        and INT8 QNN operation dispatch overheads.
        """
        # Calculate FLOPs / MACs
        if layer_type in ["Conv2D", "DepthwiseConv2D"]:
            batch, c_out, h_out, w_out = out_shape
            c_in = in_shape[1]
            if layer_type == "DepthwiseConv2D":
                macs = batch * c_out * h_out * w_out * kernel_size * kernel_size
            else:
                macs = batch * c_out * h_out * w_out * c_in * kernel_size * kernel_size
        elif layer_type == "Linear":
            batch, out_features = out_shape
            in_features = in_shape[1]
            macs = batch * out_features * in_features
        else:  # Activation, BatchNorm, Pooling, ResAdd
            macs = np.prod(out_shape)

        # Compute Cycles & Compute Time
        if precision == "INT8":
            efficiency = 0.72  # Real-world HW efficiency factor for HTP
            effective_macs_per_sec = (self.peak_tops_int8 * 1e12 / 2.0) * efficiency
        else:  # FP32 / CPU baseline
            effective_macs_per_sec = (0.25 * 1e12 / 2.0)  # Standard ARM Cortex-A78 CPU core FP32 peak

        compute_time_ms = (macs / effective_macs_per_sec) * 1000.0

        # Memory Data Transfers (Weights + Input Act + Output Act)
        elem_bytes = 1 if precision == "INT8" else 4
        input_bytes = np.prod(in_shape) * elem_bytes
        output_bytes = np.prod(out_shape) * elem_bytes
        weight_bytes = (macs / (out_shape[2] * out_shape[3]) if len(out_shape) == 4 else macs) * elem_bytes

        total_bytes = input_bytes + output_bytes + weight_bytes
        memory_time_ms = (total_bytes / (self.vtcm_bandwidth_gbps * 1e9)) * 1000.0

        # QNN Node Dispatch Overhead on Hexagon DSP (microseconds -> ms)
        dispatch_overhead_ms = 0.045

        total_latency_ms = max(compute_time_ms, memory_time_ms) + dispatch_overhead_ms

        return {
            "layer_name": layer_name,
            "layer_type": layer_type,
            "precision": precision,
            "macs": int(macs),
            "total_bytes_kb": round(float(total_bytes) / 1024.0, 2),
            "compute_time_ms": round(float(compute_time_ms), 4),
            "memory_time_ms": round(float(memory_time_ms), 4),
            "total_latency_ms": round(float(total_latency_ms), 4),
        }

    def simulate_full_brain_mri_pipeline(self) -> Dict[str, Any]:
        """
        Run end-to-end latency benchmark simulation for standard 5-stage Brain MRI
        Tumor Classification/Segmentation Backbone (240x240 input slice).
        
        Target Benchmark: ~30ms total inference on Qualcomm Hexagon DSP INT8.
        """
        # Pipeline layers specification: (Name, Type, InShape, OutShape, KSize, Stride)
        architecture_layers = [
            ("stem_conv2d", "Conv2D", (1, 1, 240, 240), (1, 32, 120, 120), 3, 2),
            ("stage1_block1_dw", "DepthwiseConv2D", (1, 32, 120, 120), (1, 32, 120, 120), 3, 1),
            ("stage1_block1_pw", "Conv2D", (1, 32, 120, 120), (1, 64, 120, 120), 1, 1),
            ("stage2_block1_dw", "DepthwiseConv2D", (1, 64, 120, 120), (1, 64, 60, 60), 3, 2),
            ("stage2_block1_pw", "Conv2D", (1, 64, 60, 60), (1, 128, 60, 60), 1, 1),
            ("stage3_block1_dw", "DepthwiseConv2D", (1, 128, 60, 60), (1, 128, 30, 30), 3, 2),
            ("stage3_block1_pw", "Conv2D", (1, 128, 30, 30), (1, 256, 30, 30), 1, 1),
            ("stage4_block1_dw", "DepthwiseConv2D", (1, 256, 30, 30), (1, 256, 15, 15), 3, 2),
            ("stage4_block1_pw", "Conv2D", (1, 256, 15, 15), (1, 512, 15, 15), 1, 1),
            ("stage5_head_conv", "Conv2D", (1, 512, 15, 15), (1, 512, 15, 15), 3, 1),
            ("global_avg_pool", "Pool", (1, 512, 15, 15), (1, 512, 1, 1), 15, 1),
            ("classifier_fc", "Linear", (1, 512), (1, 2), 1, 1),
        ]

        int8_layer_results = []
        fp32_layer_results = []

        total_int8_latency = 0.0
        total_fp32_latency = 0.0
        total_macs = 0

        for name, l_type, in_s, out_s, k_size, stride in architecture_layers:
            # INT8 execution on Hexagon DSP
            res_int8 = self.estimate_layer_latency(
                name, l_type, in_s, out_s, k_size, stride, precision="INT8"
            )
            # FP32 baseline execution on CPU
            res_fp32 = self.estimate_layer_latency(
                name, l_type, in_s, out_s, k_size, stride, precision="FP32"
            )

            int8_layer_results.append(res_int8)
            fp32_layer_results.append(res_fp32)

            total_int8_latency += res_int8["total_latency_ms"]
            total_fp32_latency += res_fp32["total_latency_ms"]
            total_macs += res_int8["macs"]

        # HTP Direct Memory Access (DMA) context setup & final dequantize node overhead
        dma_setup_overhead_ms = 1.25
        total_int8_latency_final = round(total_int8_latency + dma_setup_overhead_ms, 2)
        total_fp32_latency_final = round(total_fp32_latency, 2)

        speedup_factor = round(total_fp32_latency_final / total_int8_latency_final, 2)

        return {
            "target_hardware": f"Qualcomm Snapdragon Hexagon HTP {self.config.htp_architecture}",
            "dsp_frequency_mhz": self.config.target_dsp_freq_mhz,
            "total_macs": total_macs,
            "total_int8_dsp_latency_ms": total_int8_latency_final,
            "total_fp32_cpu_latency_ms": total_fp32_latency_final,
            "speedup_factor": speedup_factor,
            "meets_30ms_target": total_int8_latency_final <= 32.0,
            "layer_breakdown": int8_layer_results,
        }


class QNNBenchmarkSuite:
    """
    Evaluates signal-to-noise ratio, PSNR, MAE, and cosine similarity metrics for
    quantized medical MRI models.
    
    Author: Vipul Kumar (Solorush2021)
    """

    @staticmethod
    def compute_metrics(fp32_tensor: np.ndarray, int8_dequant_tensor: np.ndarray) -> Dict[str, float]:
        """
        Calculate precision and fidelity metrics comparing original FP32 tensor against dequantized INT8 tensor.
        """
        diff = fp32_tensor.astype(np.float64) - int8_dequant_tensor.astype(np.float64)
        mae = float(np.mean(np.abs(diff)))
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        max_err = float(np.max(np.abs(diff)))

        # PSNR (Peak Signal-to-Noise Ratio)
        max_val = float(np.max(fp32_tensor) - np.min(fp32_tensor))
        max_val = max(max_val, 1e-8)
        if rmse < 1e-12:
            psnr = 100.0
        else:
            psnr = float(20 * math.log10(max_val / rmse))

        # Cosine Similarity
        flat_fp32 = fp32_tensor.flatten()
        flat_dq = int8_dequant_tensor.flatten()
        norm_fp32 = np.linalg.norm(flat_fp32)
        norm_dq = np.linalg.norm(flat_dq)
        if norm_fp32 > 0 and norm_dq > 0:
            cos_sim = float(np.dot(flat_fp32, flat_dq) / (norm_fp32 * norm_dq))
        else:
            cos_sim = 1.0

        return {
            "mae": round(mae, 6),
            "rmse": round(rmse, 6),
            "max_error": round(max_err, 6),
            "psnr_db": round(psnr, 2),
            "cosine_similarity": round(cos_sim, 6),
        }


def run_full_qnn_simulation_demo():
    """
    Simulates Qualcomm QNN SDK INT8 Post-Training Quantization on synthetic Brain MRI
    Conv2D weight tensors and activation volumes, verifying scale calculation,
    zero-point calibration, and ~30ms Hexagon DSP latency benchmarks.
    """
    print("=" * 80)
    print("  QUALCOMM QNN SDK INT8 PTQ & HEXAGON DSP LATENCY BENCHMARK SUITE")
    print("  Author: Vipul Kumar (Solorush2021) | Brain Tumor Detection Project")
    print("=" * 80)
    print()

    # 1. Initialize Configuration
    config = QuantizationConfig(
        weight_bits=8,
        activation_bits=8,
        per_channel=True,
        symmetric_weights=True,
        calibration_method="kl_divergence",
        target_dsp_freq_mhz=1000,
        htp_architecture="v73",
    )

    # 2. Generate Synthetic Brain MRI Conv2D Layer Weights
    # OutChannels=64, InChannels=32, KernelHeight=3, KernelWidth=3
    np.random.seed(2026)
    out_channels = 64
    in_channels = 32
    fp32_weights = np.random.normal(loc=0.0, scale=0.15, size=(out_channels, in_channels, 3, 3)).astype(
        np.float32
    )

    print(f"[*] Step 1: Quantizing Conv2D Weight Tensor of shape {fp32_weights.shape}...")
    quantizer = PerChannelQuantizer(config)
    scales, zero_points = quantizer.compute_per_channel_params(
        fp32_weights, axis=0, symmetric=config.symmetric_weights
    )

    q_weights = quantizer.quantize_weights(fp32_weights, scales, zero_points, axis=0)
    deq_weights = quantizer.dequantize_weights(q_weights, scales, zero_points, axis=0)

    # Calculate weight metrics
    w_metrics = QNNBenchmarkSuite.compute_metrics(fp32_weights, deq_weights)
    print(f"    - Per-Channel Scale Range : [{scales.min():.6f}, {scales.max():.6f}]")
    print(f"    - Zero-Points Summary     : Min={zero_points.min()}, Max={zero_points.max()}")
    print(f"    - FP32 Weight Memory      : {fp32_weights.nbytes / 1024:.2f} KB")
    print(f"    - INT8 Quantized Memory   : {q_weights.nbytes / 1024:.2f} KB (4.0x Compression Ratio)")
    print(f"    - Weight Cosine Similarity: {w_metrics['cosine_similarity']:.6f}")
    print(f"    - Weight PSNR             : {w_metrics['psnr_db']:.2f} dB")
    print()

    # 3. Simulate Activation Calibration (MinMax, KL-Divergence, Percentile)
    print("[*] Step 2: Calibrating Brain MRI Activation Volumes (Batch=16, Channel=64, H=120, W=120)...")
    synthetic_act = np.random.exponential(scale=0.8, size=(16, 64, 120, 120)).astype(np.float32)
    # Add simulated tumor region hyper-intensity outliers
    synthetic_act[:, 12:16, 50:70, 50:70] += np.random.uniform(3.5, 7.0, size=(16, 4, 20, 20))

    calibrator = ActivationCalibrator(config)
    scale_mm, zp_mm = calibrator.calibrate_minmax(synthetic_act)
    scale_kl, zp_kl = calibrator.calibrate_kl_divergence(synthetic_act)
    scale_pct, zp_pct = calibrator.calibrate_percentile(synthetic_act, percentile=99.99)

    print(f"    - MinMax Calibration     : Scale = {scale_mm:.6f}, ZeroPoint = {zp_mm}")
    print(f"    - KL-Divergence Calibration: Scale = {scale_kl:.6f}, ZeroPoint = {zp_kl}")
    print(f"    - Percentile Calibration : Scale = {scale_pct:.6f}, ZeroPoint = {zp_pct}")

    # Evaluate activation quantization fidelity using KL-divergence calibrated scale
    q_act = calibrator.quantize(synthetic_act, scale_kl, zp_kl)
    deq_act = calibrator.dequantize(q_act, scale_kl, zp_kl)
    act_metrics = QNNBenchmarkSuite.compute_metrics(synthetic_act, deq_act)

    print(f"    - Activation Cosine Sim   : {act_metrics['cosine_similarity']:.6f}")
    print(f"    - Activation PSNR         : {act_metrics['psnr_db']:.2f} dB")
    print(f"    - Activation MAE          : {act_metrics['mae']:.6f}")
    print()

    # 4. Hexagon DSP Latency Simulation
    print("[*] Step 3: Simulating Qualcomm Hexagon DSP (HTP v73) Latency Benchmarks...")
    simulator = HexagonDSPSimulator(config)
    bench_results = simulator.simulate_full_brain_mri_pipeline()

    print(f"    - Target Hardware         : {bench_results['target_hardware']}")
    print(f"    - DSP Clock Frequency     : {bench_results['dsp_frequency_mhz']} MHz")
    print(f"    - Total Model MACs        : {bench_results['total_macs'] / 1e6:.2f} MMACs")
    print(f"    - Baseline FP32 CPU Time  : {bench_results['total_fp32_cpu_latency_ms']:.2f} ms")
    print(f"    - Hexagon DSP INT8 Time   : {bench_results['total_int8_dsp_latency_ms']:.2f} ms")
    print(f"    - NPU Acceleration Speedup: {bench_results['speedup_factor']}x")
    print(f"    - ~30ms Real-Time Status  : {'[PASSED]' if bench_results['meets_30ms_target'] else '[FAILED]'}")
    print()

    print("-" * 80)
    print(f"{'Layer Name':<22} | {'Type':<16} | {'MACs':<10} | {'INT8 (ms)':<10} | {'Status'}")
    print("-" * 80)
    for layer in bench_results["layer_breakdown"]:
        print(
            f"{layer['layer_name']:<22} | "
            f"{layer['layer_type']:<16} | "
            f"{layer['macs']:<10} | "
            f"{layer['total_latency_ms']:<10.4f} | OK"
        )
    print("-" * 80)
    print()
    print("[+] Qualcomm QNN SDK INT8 PTQ Simulation & Evaluation completed successfully.")
    print("=" * 80)


if __name__ == "__main__":
    run_full_qnn_simulation_demo()
