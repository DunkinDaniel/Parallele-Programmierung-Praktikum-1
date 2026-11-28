#pragma once

#include <vector>
#include <algorithm>
#include <stdexcept>
namespace dnn {



double dotProduct(const std::vector<double>& a, const std::vector<double>& b);

double sum(const std::vector<double>& values);

// Encodes value as a one-hot vector of numClasses elements: the element at index value is 1.0
// and every other element is 0.0. Throws std::out_of_range if value is negative or >= numClasses.
std::vector<double> encodeAsOneHot(double value, std::size_t numClasses);

template<typename T>
std::vector<double> normalize(const std::vector<T>& values){
    
    //look at exceptions for empty vectors and vectors where max val is zero
    if(values.empty()){
        throw std::logic_error("cant perform operation on emtpy vector");
    }

    double maxVal =  static_cast<double>( * std::max_element(values.begin(), values.end()));
    
    if(maxVal == 0){
        throw std::logic_error("cant divide by zero");
    }

    std::vector<double> normalizedVal;

    for(std::size_t i = 0; i < values.size(); i++){

        normalizedVal.push_back(static_cast<double>(values[i])/maxVal);

    }
    return normalizedVal;

}

template<typename T>
std::vector<double> normalize(const std::vector<T>& values, int maxValue){
       
    //look at exceptions for empty vectors and if max val is zero

    if(maxValue == 0){
        throw std::logic_error("cant divide by zero");
    }

    if(values.empty()){
        throw std::logic_error("cant perform operation on emtpy vector");
    }


    std::vector<double> normalizedVal;
    for(std::size_t i = 0; i < values.size(); i++){

        normalizedVal.push_back(static_cast<double>(values[i])/maxValue);

    }    
     return normalizedVal;   

}



}
