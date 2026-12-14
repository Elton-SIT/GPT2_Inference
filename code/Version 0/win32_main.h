#pragma once

#ifdef __cplusplus
extern "C"{
#endif
#include <stdint.h>
#include <stdio.h>

#ifndef COMPILER_MSVC
#define COMPILER_MSVC 0
#endif

#ifndef COMPILER_LLVM
#define COMPILER_LLVM 0
#endif


#if !COMPILER_MSVC && !COMPILER_LLVM
#if _MSC_VER
#undef COMPILER_MSVC
#define COMPILER_MSVC 1
#else
#undef COMPILER_LLVM
#define COMPILER_LLVM 1
#endif
#endif


typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

typedef int8_t i8;
typedef int16_t i16;
typedef int32_t i32;
typedef int64_t i64;

typedef float f32;
typedef double f64;

typedef int32_t b32;

/*
 *SLOW_BUILD - slow code eg asserts allowed
 *INTERNAL_BUILD - dev build
 */
#if SLOW_BUILD
//quick and dirty platform independant assert 
#define Assert(Expression) if(!(Expression)) {*(i32*)0 = 0;}
#else
#define Assert(Expression)
#endif

#define Min(A, B) ((A < B) ? (A) : (B))
#define Max(A, B) ((A > B) ? (A) : (B))
#define ArrayCount(Array) (sizeof(Array) / sizeof(Array[0]))
#define Kilobytes(Value) (Value * 1024ULL)
#define Megabytes(Value) (Kilobytes(Value) * 1024ULL)
#define Gigabytes(Value) (Megabytes(Value) * 1024ULL)
#define Terabytes(Value) (Gigabytes(Value) * 1024ULL)

struct DEBUGReadFileResult {
  void* file_memory;
  u32 file_size;
};

#define is_aligned(POINTER, BYTE_COUNT) \
    (((uintptr_t)(const void *)(POINTER)) % (BYTE_COUNT) == 0)

//honestly right now the "arena" is really just used as a fat stack
struct Memory_Arena {
  size_t size;
  size_t used;
  size_t highest_used;  //only for recording sake
  void* base;
};

static inline void InitializeArena(Memory_Arena* arena,
                     size_t memory_size,
                     void* addr) {
  arena->size = memory_size;
  arena->base = addr;
  arena->used = 0;
}

static inline void* PushStruct_(Memory_Arena* arena, size_t struct_size) {
  Assert(arena->used + struct_size <= arena->size);
  void* addr = (u8*)arena->base + arena->used;
  arena->used += struct_size;

  //for recording purposes
  if(arena->used > arena->highest_used) {
    arena->highest_used = arena->used;
  }

  return addr;
}

static inline void* PopStruct_(Memory_Arena* arena, size_t struct_size) {

  Assert(arena->used - struct_size >= 0);
  arena->used -= struct_size;
  void* addr = (u8*)arena->base + arena->used;

  return addr;
}

#define PushStruct(Arena, type) (type*)PushStruct_(Arena, sizeof(type))
#define PopStruct(Arena, type) (type*)PopStruct_(Arena, sizeof(type))
#define PushArray(Arena, type, count) (type*)PushStruct_(Arena, count * sizeof(type))
#define PopArray(Arena, type, count) (type*)PopStruct_(Arena, count * sizeof(type))

#ifdef __cplusplus
}
#endif
