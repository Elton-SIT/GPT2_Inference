#pragma once

#define END_OF_TEXT 50256

#include <vector>
#include <unordered_map>
#include <string_view>

//not sure how to output this
struct InferenceInput {
  //TODO change this to be a circular buffer of size 1024
  std::vector<u32> encoded_tokens;
};

struct BBPE {
  u8* text;
  std::vector<u32> counts;
  std::vector<std::string_view> views;
};

struct Embedding{
  std::unordered_map<std::string_view, u32> token_to_id;
  std::vector<std::string_view> id_to_token;
};

