// VISUAL REGISTRY: every visual a lesson file can use, by name.
//
// To add a visual: create web/src/visuals/MyVisual.tsx (default export, receives VisualProps) and add ONE line
// below in the form   "my-visual": { title: "...", source: "web/src/visuals/MyVisual.tsx", component: lazy(() => import("./MyVisual")) },
// Keep one entry per line: scripts/check_content.py reads the names from this file to validate lessons.
import { lazy } from "react";
import { VisualEntry } from "./types";

export const VISUALS: Record<string, VisualEntry> = {
  // ---- Beginner: concept animations
  "ml-pipeline": { title: "From sensor data to a prediction", source: "web/src/visuals/MlPipeline.tsx", component: lazy(() => import("./MlPipeline")) },
  "cnn-kernel": { title: "A kernel sliding across the signal", source: "web/src/visuals/CnnKernel.tsx", component: lazy(() => import("./CnnKernel")) },
  "snn-neuron": { title: "Biological neuron vs. spiking (LIF) neuron", source: "web/src/visuals/SnnNeuron.tsx", component: lazy(() => import("./SnnNeuron")) },
  "cnn-lstm": { title: "Convolutions feed an LSTM memory", source: "web/src/visuals/CnnLstm.tsx", component: lazy(() => import("./CnnLstm")) },
  "tcn-dilation": { title: "Dilated causal convolutions", source: "web/src/visuals/TcnDilation.tsx", component: lazy(() => import("./TcnDilation")) },
  "fl-wrists": { title: "35 people, one model, no shared data", source: "web/src/visuals/FlWrists.tsx", component: lazy(() => import("./FlWrists")), wide: true },
  "fl-privacy": { title: "Federated learning keeps data private", source: "web/src/visuals/FlPrivacy.tsx", component: lazy(() => import("./FlPrivacy")) },
  // ---- Intermediate: maths playgrounds
  "lif-sim": { title: "LIF neuron playground", source: "web/src/visuals/LifSim.tsx", component: lazy(() => import("./LifSim")) },
  "rate-coding": { title: "Rate coding: numbers to spikes", source: "web/src/visuals/RateCoding.tsx", component: lazy(() => import("./RateCoding")) },
  "conv-calc": { title: "Convolution, step by step", source: "web/src/visuals/ConvCalc.tsx", component: lazy(() => import("./ConvCalc")) },
  "lstm-gates": { title: "LSTM gates control memory", source: "web/src/visuals/LstmGates.tsx", component: lazy(() => import("./LstmGates")) },
  "fedavg-calc": { title: "FedAvg weighted averaging", source: "web/src/visuals/FedAvgCalc.tsx", component: lazy(() => import("./FedAvgCalc")) },
  "softmax-ce": { title: "Softmax and cross-entropy", source: "web/src/visuals/SoftmaxCe.tsx", component: lazy(() => import("./SoftmaxCe")) },
  "gradient-descent": { title: "Gradient descent", source: "web/src/visuals/GradientDescent.tsx", component: lazy(() => import("./GradientDescent")) },
  // ---- Intermediate: comparison (real trained models)
  "data-explorer": { title: "Explore the smartwatch data", source: "web/src/visuals/DataExplorer.tsx", component: lazy(() => import("./DataExplorer")), wide: true },
  "live-inference": { title: "Live inference with the trained models", source: "web/src/visuals/LiveInference.tsx", component: lazy(() => import("./LiveInference")), wide: true },
  "model-compare": { title: "Model head-to-head", source: "web/src/visuals/ModelCompare.tsx", component: lazy(() => import("./ModelCompare")) },
  "robustness-chart": { title: "Missing-sensor robustness", source: "web/src/visuals/RobustnessChart.tsx", component: lazy(() => import("./RobustnessChart")) },
  "training-curves": { title: "Training curves", source: "web/src/visuals/TrainingCurves.tsx", component: lazy(() => import("./TrainingCurves")) },
  "confusion-matrix": { title: "Confusion matrix", source: "web/src/visuals/ConfusionMatrix.tsx", component: lazy(() => import("./ConfusionMatrix")) },
  "fl-results": { title: "Centralized vs FedAvg vs FedProx (real runs)", source: "web/src/visuals/FlResults.tsx", component: lazy(() => import("./FlResults")), wide: true },
  "embedding-map": { title: "Learned representations", source: "web/src/visuals/EmbeddingMap.tsx", component: lazy(() => import("./EmbeddingMap")), wide: true },
  // ---- Intermediate: what-ifs
  "fl-whatif": { title: "Federated what-if simulator", source: "web/src/visuals/FlWhatIf.tsx", component: lazy(() => import("./FlWhatIf")), wide: true },
  // ---- Advanced
  "config-builder": { title: "Experiment builder", source: "web/src/visuals/ConfigBuilder.tsx", component: lazy(() => import("./ConfigBuilder")), wide: true },
  "code-map": { title: "Map of the code", source: "web/src/visuals/CodeMap.tsx", component: lazy(() => import("./CodeMap")), wide: true },
};
