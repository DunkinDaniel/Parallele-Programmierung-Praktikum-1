#include <loss/BinaryCrossEntropy.h>

#include <MathUtils.h>

#include <algorithm>
#include <cmath>

namespace dnn {

std::string BinaryCrossEntropy::getName() const {
    return "binary_cross_entropy";
}





double BinaryCrossEntropy::getCostValue(const std::vector<double>& predictedOutput, const std::vector<double>& actualOutput) const {

    //create vectors p,q and r for dinal getCostValue calculation
    std::vector<double> p;
    std::vector<double> q;
    std::vector<double> r;
    //n is the lenght of the vector
    double n = predictedOutput.size(); //--> maybe throw exception for case n=0?!
   

    //transform is used to perform an operation on every object inside of predictOutput and push the result to vector p
    std::transform(predictedOutput.begin(), predictedOutput.end(), std::back_inserter(p),
    [this](double value){
           return log(clampProbability(value));
        }
    );
    
    //transform is used to perform an operation on every object inside of predictOutput and push the result to vector q
    std::transform(predictedOutput.begin(), predictedOutput.end(), std::back_inserter(q),
    [this](double value){
           return log(1-clampProbability(value));
        }
    );

    //transform is used to perform an operation on every object inside of predictOutput and push the result to vector r
    std::transform(actualOutput.begin(), actualOutput.end(), std::back_inserter(r),
    [](double value){
           return 1-value;
        }
    );

    return -(dotProduct(actualOutput, p) + dotProduct(r,q)) / n;

    
    }



    double BinaryCrossEntropy::getAccuracyValue(const std::vector<double>& predictedOutput, const std::vector<double>& actualOutput) const {
        
        std::vector<double> v;
        double n = predictedOutput.size();
        double correct=0;

        std::transform(predictedOutput.begin(), predictedOutput.end(), std::back_inserter(v),
        [](double value){
           if(value > 0.5){
            return 1.0;
           };
           return 0.0;
        });

        for(size_t i = 0; i <actualOutput.size(); i++){
            if (actualOutput[i] == v[i]){
                correct++;
            }
        }

        return correct/n;

    

    }


    std::vector<double> BinaryCrossEntropy::getGradient(const std::vector<double>& predictedOutput, const std::vector<double>& actualOutput) const{

        std::vector<double> g;
        double n = predictedOutput.size();


        //takes both output vectors and iterates through them and inserts their values into the wanted formula

        std::transform(actualOutput.begin(), actualOutput.end(), predictedOutput.begin() ,std::back_inserter(g),
        [this,n](double x, double y){
           return -((x/clampProbability(y)) - ((1-x)/(1-clampProbability(y))))/n;
        });


    

        return g;

    }
}



