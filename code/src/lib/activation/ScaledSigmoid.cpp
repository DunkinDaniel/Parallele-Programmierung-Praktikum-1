#include <activation/ScaledSigmoid.h>
#include <cmath>
namespace dnn{

ScaledSigmoid::ScaledSigmoid(double min, double max){
    this -> min = min;
    this -> max = max;
};

double ScaledSigmoid::activation(double x){
    return getMin() + (getMax() - getMin()) * (1/ (1 + std::exp(-x)));
}

double ScaledSigmoid::activationBackwards(double x){
    
    return (getMax() - getMin()) * (1 / (1 + std::exp(-x))) * (1 - (1/(1 + std::exp(-x))));

}

std::string ScaledSigmoid::getName() const{
    return "scaled_sigmoid";
}

double ScaledSigmoid::getMin() const{
    return min;
}

double ScaledSigmoid::getMax() const{
    return max;
}









}