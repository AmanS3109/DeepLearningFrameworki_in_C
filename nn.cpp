#include<time.h>

#define NN_IMPLEMENTATION

#include "nn.h"
#include<iostream>
#include<math.h>
using namespace std;


float td_xor[] = {
	0, 0, 0,
	0, 1, 1,
	1, 0, 1,
	1, 1, 0,
};

float td_or[] = {
	0, 0, 0,
	0, 1, 1,
	1, 0, 1,
	1, 1, 1,
}; 


int main(void){

	srand(time(0));

	float *td = td_or;

	size_t stride = 3;

	size_t n = 4;

	Mat ti = {
		.rows = n,
		.cols = 2,
		.stride = stride,
		.es = td,
	};
	
	Mat to = {
		.rows = n,
		.cols = 1,
		.stride = stride,
		.es = td + 2,
	};

        size_t arch[] = {2, 1};
	NN nn = nn_alloc(arch, ARRAY_LEN(arch));
	NN g  = nn_alloc(arch, ARRAY_LEN(arch));

	nn_rand(nn, 0.0f, 1.0f);
	
	mat_copy(NN_INPUT(nn), mat_row(ti, 0));
	nn_forward(nn);
	MAT_PRINT(NN_OUTPUT(nn));
	
	float eps = 1e-1;
        float rate = 1e-1;

	cout << "cost " << nn_cost(nn, ti, to) << endl; 
	for (size_t i = 0; i < 100*1000; ++i){
		nn_finite_diff(nn, g, eps, ti, to);
		nn_learn(nn, g, rate);
		cout << "cost " << nn_cost(nn, ti, to) << endl;
	}

	for (size_t i = 0; i < 2; ++i){
		for (size_t j = 0; j < 2; ++j){
			MAT_AT(NN_INPUT(nn), 0, 0) = i;
			MAT_AT(NN_INPUT(nn), 0, 1) = j;
			nn_forward(nn);
			cout << i << "^ " << j << "= " << round(MAT_AT(NN_OUTPUT(nn), 0, 0)) << endl;
		}
	}
	return 0;

}
