#include <MathUtils.h>

#include <stdexcept>
#include <string>

namespace dnn {

std::vector<double> encodeAsOneHot(double value, std::size_t numClasses) {
    if (value < 0.0 || value >= static_cast<double>(numClasses)) {
        throw std::out_of_range("encodeAsOneHot: value " + std::to_string(value) + " is out of range for " +
                                std::to_string(numClasses) + " classes");
    }

    std::vector<double> encoded(numClasses, 0.0);
    encoded[static_cast<std::size_t>(value)] = 1.0;
    return encoded;
}

double dotProduct(const std::vector<double>& a, const std::vector<double>& b){
    
    //check if vectors have same size
    if(a.size() != b.size()){
        throw std::logic_error("size of vectors is not equal");
    }
    double dotProduct = 0;

    for(std::size_t i = 0; i < a.size(); i++){
        dotProduct = dotProduct + (a[i] * b[i]);
    }

    return dotProduct;
}


double sum(const std::vector<double>& values){

    double sum = 0;

    for(int i = 0; i < values.size(); i++){
        sum = sum + values[i];
    }

    return sum;

}



}
