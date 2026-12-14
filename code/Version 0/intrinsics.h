#pragma once

#include "win32_main.h" 

#define PI 3.14159265359f

inline u32 SafeTruncateUInt64(u64 val) {
  //TODO change to uint32 max
  Assert(val <= 0xFFFFFFFF);
  u32 result = (u32)val;
  return result;
}

#include <string.h>
//because I know my computer is little endian, just memcpy
inline u64 LoadU64_LE(u8* ptr) {
  u64 result;
  memcpy(&result, ptr, sizeof(result));

  return result;
}
inline u32 LoadU32_LE(u8* ptr) {
  u32 result;
  memcpy(&result, ptr, sizeof(result));

  return result;
}

//inline f32 LoadF32_LE(u8* ptr) {
//  f32 result;
//  memcpy(&result, ptr, sizeof(result));
//
//  return result;
//}

inline f32 LoadF32_LE(u8* ptr) {
  //u32 temp = (ptr[0] | (ptr[1] << 8) | (ptr[2] << 16) | (ptr[3] << 24));
  //f32 result = *(f32*)((u32*)&temp);
  f32 result;
  memcpy(&result, ptr, sizeof(result));

  return result;
}

#include "math.h"
#include <stdlib.h>

inline f32 Exp(f32 e) {
  f32 result = (f32)exp(e);
  return result;
}
inline f32 Pow(f32 base, f32 exp) {
  f32 result = powf(base, exp);
  return result;
}

inline i32 SignBit(i32 val) {
  i32 result = val >= 0 ? 1 : -1;

  return result;
}

inline f32 Sqrt(f32 v) {
  f32 result = sqrtf(v);
  return result;
}

inline f32 Abs(f32 v) {
  f32 result = fabsf(v);

  return result;
}

inline i32 FloorF32toI32(f32 val) {
  i32 result = (i32)floorf(val);
  return result;
}

inline i32 CeilF32toI32(f32 val) {
  i32 result = (i32)ceilf(val);
  return result;
}

inline i32 RoundF32toI32(f32 val) {
  i32 result = (i32)roundf(val);
  return result;
}

inline u32 RoundF32toU32(f32 val) {
  u32 result = (u32)roundf(val);
  return result;
}

inline i32 TruncateF32toI32(f32 val) {
  i32 result = (i32)(val);
  return result;
}

inline f32 Sin(f32 val) {
  f32 result = sinf(val);
  return result;
}

inline f32 Cos(f32 val) {
  f32 result = cosf(val);
  return result;
}

inline f32 ATan2(f32 y, f32 x) {
  f32 result = atan2f(y, x);
  return result;
}

inline f32 TanH(f32 val) {
  f32 result = tanhf(val);
  return result;
}

struct BitScanResult {
  b32 found;
  u32 index;
};

static inline BitScanResult FindLeastSigSetBit(u32 val) {
  BitScanResult result{};
#if COMPILER_MSVC
  result.found = _BitScanForward((unsigned long*)&result.index, val);
#else
  for(u32 test = 0; test < 32; ++test) {
    if(val & (1 << test)) {
      result.found = true;
      result.index = test;
      break;
    }
  }
#endif
  return result;
}

static inline u32 RotateLeft(u32 val, i32 shift) {
  u32 result = _rotl(val, shift);

  return result;
}

static inline u32 RotateRight(u32 val, i32 shift) {
  u32 result = _rotr(val, shift);

  return result;
}
