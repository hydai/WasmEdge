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

inline constexpr uint32_t kLegacyBinaryVersion = 4;
inline constexpr uint32_t kBinaryVersion = 5;

constexpr bool supportsBinaryVersion(uint32_t Version) noexcept {
  return Version == kLegacyBinaryVersion || Version == kBinaryVersion;
}

class Metering {
public:
  constexpr Metering() noexcept = default;
  constexpr explicit Metering(uint32_t Value,
                              uint32_t Binary = kLegacyBinaryVersion) noexcept
      : Word(Value), BinaryVersion(Binary) {}
  constexpr Metering(bool Count, bool Cost) noexcept
      : Word(Version | flags(Count, Cost)),
        BinaryVersion(Cost ? kBinaryVersion : kLegacyBinaryVersion) {}

  constexpr uint32_t getBinaryVersion() const noexcept { return BinaryVersion; }

  constexpr uint32_t encode() const noexcept { return Word; }
  /// Gas needs binary version 5: a version 4 artifact charges the shared total
  /// itself, without a call to the runtime.
  constexpr bool supports(bool Count, bool Cost) const noexcept {
    const auto Required = flags(Count, Cost);
    return Required == 0 ||
           ((Word & ~Channels) == Version && (Word & Required) == Required &&
            (!Cost || BinaryVersion == kBinaryVersion));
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
  uint32_t BinaryVersion = kLegacyBinaryVersion;
};

} // namespace AOT
} // namespace WasmEdge
