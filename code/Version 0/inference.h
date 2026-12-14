#pragma once

#include "win32_main.h" //for debugfileresult

//Tokenized representation of text
//dont do anything funny, just be piggy first

static inline u8* NextAfterChar(u8* ptr, char c) {
  while(*ptr++ != c);
  return ptr;
}

//data is always f32 in this case
struct Tensor {
  u64 data_start;
  u64 data_end;

  union {
    struct {
      u32 x; u32 y; u32 z; u32 w; 
    };
    struct {
      u32 i; u32 j; u32 k; u32 l; 
    };
    u32 shape[4];
  };
  //its probably not more then 32 chars, c-style string, but sus,
  //See ExtractTensor
  char name[32];
};


//this FlatMatrix class is purely placeholder but probably gona stay lmao
struct FlatMatrix{
  f32* data;
  union {
    struct {
      u32 row;
      u32 col;
    };
    u32 dims[2];
  };
};

struct MatrixView {
  FlatMatrix mat;
  u32 offset;
  union {
    struct {
      u32 row;
      u32 col;
    };
    u32 dims[2];
  };
};


// Represents 1 layer of params, of attention, layer norm, MLP
struct LayerParams {
  // Layer normalization, ln_1 for after attn, ln_2 for after MLP
  FlatMatrix ln_1_weight;       //768
  FlatMatrix ln_1_bias;         //768
  FlatMatrix ln_2_weight;       //768
  FlatMatrix ln_2_bias;         //768

  // Self Attention?
  // this is just a 1024,1024 lower triangle matrix, useless in inference
  FlatMatrix attn_bias;         //1,1,1024,1024

  // 12 heads...going to guess its stacked in order, assume q0,q1,..qn, k0, k1..
  FlatMatrix attn_attn_weight;  //768, 2304
  FlatMatrix attn_attn_bias;    //2304

  FlatMatrix attn_proj_weight;  //768, 768
  FlatMatrix attn_proj_bias;    //768

  // Will assume this for now
  // MLP Feedforward? - my guess is
  // E_in * fc_weight + fc_bias = E_up
  // E_up * pr_weight + pr_bias = E_out
  FlatMatrix mlp_fc_weight;     //768, 3072
  FlatMatrix mlp_fc_bias;       //3072
  FlatMatrix mlp_proj_weight;   //3072, 768
  FlatMatrix mlp_proj_bias;     //768
};

struct LoadedParams {
  DEBUGReadFileResult file_data;  //all the weights and stuff are here
                                  //not sure if want to copy out into own data structure
                                  //maybe since everything is matrix mul, its okay to leave it
  //eventually can probably convert into another format,
  //no need to store chars/directly store offset pointers?
  FlatMatrix token_embedding;         //1024, 768
  FlatMatrix position_embedding;      //50257, 768
  FlatMatrix ln_f_weight;             //768
  FlatMatrix ln_f_bias;               //768

  LayerParams layers[12]; //we know there are exactly 12 layers
};

