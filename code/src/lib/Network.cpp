#include <Network.h>

#include <iostream>
#include <stdexcept>
#include <string>

namespace dnn {

Network::Network(std::vector<std::tuple<std::vector<std::vector<double>>, std::vector<double>, ActivationFunction*>> layerParameters,
                 LossFunction* lossFunction)
    : ownedLossFunction(lossFunction) {
    layers.reserve(layerParameters.size());
    for (auto& [weights, bias, activationFunction] : layerParameters) {
        const uint64_t outputSize = weights.size();
        const uint64_t inputSize = weights.empty() ? 0 : weights[0].size();
        Layer* layer = new Layer(layers.size(), /*seed=*/0, inputSize, outputSize, activationFunction);
        layer->setParameters(std::move(weights), std::move(bias));
        layers.push_back(layer);
    }
}

Network::~Network() {
    for (Layer* layer : layers) {
        delete layer;  // also deletes the layer's activation function
    }
    layers.clear();
    delete ownedLossFunction;
    ownedLossFunction = nullptr;
}

Network& Network::addLayer(uint64_t inputDim, uint64_t outputDim, ActivationFunction* activationFunction) {
    Layer* layer = new Layer(layers.size(), nextSeed, inputDim, outputDim, activationFunction);
    layer->init();
    layers.push_back(layer);
    ++nextSeed;
    return *this;
}

const std::vector<double>& Network::getLayerInput(uint64_t layerId) const {
    if (layerId >= layers.size()) {
        throw std::out_of_range("Network::getLayerInput: layerId out of range");
    }
    if (layerId == 0) {
        return initialInput;
    }
    return layers[layerId - 1]->getActivationOutput();
}

void Network::fullForwardPropagation(const std::vector<double>& input) {
    initialInput = input;
    const std::vector<double>* aCurr = &initialInput;
    for (Layer* layer : layers) {
        layer->forwardPropagation(*aCurr);
        aCurr = &layer->getActivationOutput();
    }
    output = *aCurr;
}

void Network::fullBackwardPropagation(const std::vector<double>& predictedOutput, const std::vector<double>& actualOutput) {
    if (ownedLossFunction == nullptr) {
        throw std::logic_error("Network::fullBackwardPropagation: no loss function set");
    }
    std::vector<double> dACurr = ownedLossFunction->getGradient(predictedOutput, actualOutput);
    for (uint64_t i = layers.size(); i-- > 0;) {
        layers[i]->backwardPropagation(dACurr, getLayerInput(i));
        dACurr = layers[i]->getDPreviousLayerOutput();
    }
}

namespace {

// Throws std::invalid_argument if any input does not match the first layer's input size or any
// actual output does not match the last layer's output size.
void checkLayerCompatibility(const std::vector<Layer*>& layers, const std::vector<std::vector<double>>& inputs,
                             const std::vector<std::vector<double>>& actualOutputs, const char* caller) {
    if (layers.empty()) {
        return;
    }
    const std::vector<std::vector<double>>& firstWeights = layers.front()->getWeights();
    const std::size_t inputSize = firstWeights.empty() ? 0 : firstWeights[0].size();
    const std::size_t outputSize = layers.back()->getBias().size();
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i].size() != inputSize) {
            throw std::invalid_argument(std::string(caller) + ": input " + std::to_string(i) + " has size " +
                                        std::to_string(inputs[i].size()) + ", but the first layer expects " +
                                        std::to_string(inputSize));
        }
        if (actualOutputs[i].size() != outputSize) {
            throw std::invalid_argument(std::string(caller) + ": actual output " + std::to_string(i) + " has size " +
                                        std::to_string(actualOutputs[i].size()) + ", but the last layer produces " +
                                        std::to_string(outputSize));
        }
    }
}

}

void Network::trainBatch(const std::vector<std::vector<double>>& inputs, const std::vector<std::vector<double>>& actualOutputs,
                         std::size_t batchSize, int epochs, double learningRate) {
    if (ownedLossFunction == nullptr) {
        throw std::logic_error("No loss function specified");
    }
    if (inputs.empty() || inputs.size() != actualOutputs.size()) {
        throw std::invalid_argument("trainBatch: inputs/actualOutputs must be the same non-zero size");
    }
    if (batchSize == 0) {
        throw std::invalid_argument("trainBatch: batchSize must be non-zero");
    }
    checkLayerCompatibility(layers, inputs, actualOutputs, "trainBatch");


    costHistory.clear();
    accuracyHistory.clear();

    const std::size_t numSamples = inputs.size();
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        if (epoch == 1 || epoch % 10 == 0) {
            std::cout << "Epoch: " << epoch << "\n";
        }
        double epochCost = 0.0;
        double epochAccuracy = 0.0;

        for (std::size_t sample = 0; sample < numSamples; ++sample) {
            fullForwardPropagation(inputs[sample]);
            epochCost += ownedLossFunction->getCostValue(output, actualOutputs[sample]);
            epochAccuracy += ownedLossFunction->getAccuracyValue(output, actualOutputs[sample]);


            fullBackwardPropagation(output, actualOutputs[sample]);


            if (sample % batchSize == 0 || sample == numSamples - 1) {
                for (Layer* layer : layers) {
                    layer->commitToWeights(learningRate);
                }
            }
        }

        costHistory.push_back(epochCost / static_cast<double>(numSamples));
        accuracyHistory.push_back(epochAccuracy / static_cast<double>(numSamples));
    }
}

double Network::computeAccuracy(const std::vector<std::vector<double>>& inputs, const std::vector<std::vector<double>>& actualOutputs) {
    if (ownedLossFunction == nullptr) {
        throw std::logic_error("No loss function specified");
    }
    if (inputs.empty() || inputs.size() != actualOutputs.size()) {
        throw std::invalid_argument("computeAccuracy: inputs/actualOutputs must be the same non-zero size");
    }
    checkLayerCompatibility(layers, inputs, actualOutputs, "computeAccuracy");

    double totalCorrect = 0.0;
    for (std::size_t sample = 0; sample < inputs.size(); ++sample) {
        fullForwardPropagation(inputs[sample]);
        totalCorrect += ownedLossFunction->getAccuracyValue(output, actualOutputs[sample]);
    }
    return totalCorrect / static_cast<double>(inputs.size());
}

void Network::setLossFunction(LossFunction* lossFunction) {
    delete this->ownedLossFunction;
    this->ownedLossFunction = lossFunction;
}

const LossFunction* Network::getLossFunction() const {
    return ownedLossFunction;
}

const std::vector<double>& Network::getOutput() const {
    return output;
}

const std::vector<double>& Network::getCostHistory() const {
    return costHistory;
}

const std::vector<double>& Network::getAccuracyHistory() const {
    return accuracyHistory;
}

const std::vector<Layer*>& Network::getLayers() const {
    return layers;
}

void Network::setLayers(std::vector<Layer*> newLayers) {
    for (Layer* layer : layers) {
        delete layer;
    }
    layers = std::move(newLayers);
    initialInput.clear();
    output.clear();
    costHistory.clear();
    accuracyHistory.clear();
}

}
