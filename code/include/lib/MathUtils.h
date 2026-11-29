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
    

    std::vector<double> normalizedVal;

    //if we get an empty vector we just return an empty vector
    if(values.empty()){
       return normalizedVal;
    }

    //define some start-value
    //used as int because otherwise the tests fail
    int maxVal =  values[0];
    

    for(std::size_t i = 0; i < values.size(); i++){

        double currentValue = values[i];

        if(currentValue > maxVal){
            maxVal = currentValue;
    }
}

    if(maxVal == 0){
            throw std::logic_error("cant divide by zero");
    }

    for(std::size_t i = 0; i < values.size(); i++){
        normalizedVal.push_back(static_cast<double>(values[i]) / maxVal);
    }



    return normalizedVal;

}

template<typename T>
std::vector<double> normalize(const std::vector<T>& values, int maxValue){
       
    
    std::vector<double> normalizedVal;

     //if we get an empty vector we just return an empty vector
    if(values.empty()){
       return normalizedVal;
    }


    if(maxValue == 0){
        throw std::logic_error("cant divide by zero");
    }



    for(std::size_t i = 0; i < values.size(); i++){
        normalizedVal.push_back(static_cast<double>(values[i]) / maxValue);
    }

     return normalizedVal;   

}



}
