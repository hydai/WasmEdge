// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

//===-- wasmedge/aot/version.h - version definition -----------------------===//
//
// Part of the WasmEdge Project.
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the binary version signature of WasmEdge.
///
//===----------------------------------------------------------------------===//
#pragma once

#include <cstdint>

namespace WasmEdge {
namespace AOT {

static inline constexpr const uint32_t kBinaryVersion [[maybe_unused]] = 4;

class Metering {
public:
  constexpr Metering() noexcept = default;
  constexpr explicit Metering(uint32_t Value) noexcept : Word(Value) {}
  constexpr Metering(bool Count, bool Cost) noexcept
      : Word(Version | flags(Count, Cost)) {}

  constexpr uint32_t encode() const noexcept { return Word; }
  constexpr bool supports(bool Count, bool Cost) const noexcept {
    const auto Required = flags(Count, Cost);
    return Required == 0 ||
           ((Word & ~Channels) == Version && (Word & Required) == Required);
  }

private:
  static constexpr uint32_t Version = 1U << 8;
  static constexpr uint32_t Instructions = 1;
  static constexpr uint32_t Gas = 2;
  static constexpr uint32_t Channels = Instructions | Gas;
  static constexpr uint32_t flags(bool Count, bool Cost) noexcept {
    return (Count ? Instructions : 0U) | (Cost ? Gas : 0U);
  }

  uint32_t Word = 0;
};

} // namespace AOT
} // namespace WasmEdge
