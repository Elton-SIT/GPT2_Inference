#include "tokenizer.h"

static inline b32 AreBytesSame(u8* left, u8* right, u32 size) {
  b32 result = true;

  for(u32 i = 0; i < size; ++i) {
    if(left[i] != right[i]) {
      result = false;
      break;
    }
  }

  return result;
}

//format of block will be 1byte char size, n byte chars, 4byte value unsigned LE
//for now we also assume no trailer spaces, i aint writing a json parser here
static void ReadJsonKeyValue(u8** start, u8* key_buffer, u8* key_size, u32* value) {
  u8* read_ptr = *start;
  u8* buffer_ptr = key_buffer;
  u8 local_key_size = 0;
  u32 local_value = 0;

  while(*read_ptr++ != '"');  //start at the first
  while(*read_ptr != '"') {
    if(*read_ptr == '\\') {
      ++read_ptr;
    }
    *buffer_ptr++ = *read_ptr++;
    ++local_key_size;
  }
  Assert(*read_ptr == '"');
  read_ptr+= 2;

  while(*read_ptr != ',') {
    u8 diff = *read_ptr++ - '0';
    local_value *= 10;
    local_value += diff;
  }
  read_ptr++;

  *value = local_value;
  *key_size = local_key_size;
  *start = read_ptr;
}

static void MergeBBPE(BBPE* data, u8* first_token, u32 first_size, u8* second_token, u32 second_size) {

  //find matching size
  u64 first_idx = 0;
  u64 second_idx = 1;
  u32* counts = data->counts.data();
  while(first_idx < data->counts.size()) {
    u32 first_count = counts[first_idx];
    second_idx = first_idx + first_count;
    if(second_idx >= data->counts.size()) {
      break;
    }
    u32 second_count = counts[second_idx];

    b32 merged = false;
    if(first_count == first_size && second_count == second_size) {
      //Check if its the same
      if(AreBytesSame(data->text + first_idx, first_token, first_count) &&
         AreBytesSame(data->text + second_idx, second_token, second_count)) {
        counts[first_idx] += counts[second_idx];
        counts[second_idx] = 0;
        first_idx = first_idx + counts[first_idx];
        merged = true;
      }
    }

    if(!merged) {
      first_idx = second_idx;
    }
  }
}

static BBPE ReadBBPE(DEBUGReadFileResult file_result, u8* text, u64 text_count) {
  BBPE result{};
  result.text = text;
  result.counts.resize(text_count, 1);

  //prepass to combine the 2 byte space :[

  u8 space_1 = 196;
  u8 space_2 = 160;
  MergeBBPE(&result, &space_1, 1, &space_2, 1);

  u8* start = (u8*)file_result.file_memory;
  u8* ptr = start;
  //Skip the version line
  while(*ptr++ != '\n');


  //longest token is 128 bytes
  u8 first[128];
  u8 second[128];

  //until went through all the encodings
  while((ptr - start) < file_result.file_size) {

    u8* line_start = ptr;

    while(*ptr++ != ' ');
    u64 first_size = ptr - line_start - 1;
    Assert(first_size <= ArrayCount(first));
    memcpy(first, line_start, first_size);

    line_start += first_size + 1;

    while(*ptr++ != '\n');
    u64 second_size = ptr - line_start - 1;
    Assert(second_size <= ArrayCount(second));
    memcpy(second, line_start, second_size);

    //Process the bytes
    //For now just iterate through the vector and combine if u see it
    MergeBBPE(&result, first, (u32)first_size, second, (u32)second_size);

  }

  for(u64 i = 0; i < result.counts.size(); ++i) {
    if(result.counts[i]) {

      result.views.push_back(std::string_view((char*)(result.text + i), result.counts[i]));
    }
  }

  return result;
}

static void ProcessEmbeddingMap(void* memory_block, DEBUGReadFileResult* embedding, u32* mem_used) {
  u8* start = (u8*)memory_block;

  u8* write_ptr = start + 4; //reserve 4 bytes for number of elements
  u8* read_ptr = (u8*)embedding->file_memory;
  //key is defined as a pair of ", unless one is prefixed by \ in which case it does not create a pair
  u8 key_buffer[512];
  u32 value = 0;
  u8 key_size = 0;

  u32 num_eles = 0;
  while((read_ptr - (u8*)embedding->file_memory) < embedding->file_size) {
    ReadJsonKeyValue(&read_ptr, key_buffer, &key_size, &value);
    memcpy(write_ptr, &key_size, sizeof(key_size));
    write_ptr++;
    memcpy(write_ptr, key_buffer, key_size);
    write_ptr += key_size;
    memcpy(write_ptr, &value, sizeof(value));
    write_ptr += sizeof(value);
    ++num_eles;
  }
  memcpy(start, &num_eles, sizeof(num_eles));
  *mem_used = (u32)(write_ptr - start);
}

static Embedding ReadEmbFile(DEBUGReadFileResult file_result) {
  //read first 4 bytes for number of elements
  u8* start = (u8*)file_result.file_memory;
  u32 num_eles = LoadU32_LE(start);
  start += sizeof(num_eles);

  Embedding result;
  result.token_to_id.reserve(num_eles);
  result.id_to_token.resize(num_eles);

  //luckily in this case everything is sequential but still
  for(u32 i = 0; i < num_eles; ++i) {
    u8 token_size = *start;
    start += sizeof(token_size);  //size of key
    std::string_view token((char*)start, token_size);
    start+= token_size;           //size of token
    u32 value = LoadU32_LE(start);
    start += sizeof(value);       //size of value

    Assert(value < num_eles);
    result.token_to_id[token] = value;
    result.id_to_token[value] = token;
  }

  return result;
}

static InferenceInput Encode(BBPE* tokens, Embedding* map) {
  InferenceInput result;

  u64 num_tokens = tokens->views.size();
  result.encoded_tokens.reserve(num_tokens);

  for(u64 i = 0; i < num_tokens; ++i) {
    std::string_view token = tokens->views[i];
    u32 id = map->token_to_id[token];

    result.encoded_tokens.push_back(id);
  }

  return result;
}

//no idea wtf is gona be in here yet, this is purely for debug
static void Decode(InferenceInput* input, Embedding* map, char* buffer) {
  u64 num_tokens = input->encoded_tokens.size();

  char* write_ptr = buffer;
  //skip the first since its always EoS
  for(u64 i = 0; i < num_tokens; ++i) {
    u32 id = input->encoded_tokens[i];
    if(id == END_OF_TEXT) { //stop if encounter end
      break;
    }
    std::string_view token = map->id_to_token[id];
    for(u64 c = 0; c < token.size(); ++c) {
      *write_ptr++ = token.data()[c];
    }
  }

  *write_ptr++ = '\0';  //for now create it as C-style string
}

