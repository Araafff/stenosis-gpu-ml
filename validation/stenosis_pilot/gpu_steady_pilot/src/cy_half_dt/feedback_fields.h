#pragma once
// Observation fields ONLY. The pinned collision and physical OMEGA field are unchanged.
namespace feedback {
struct OBSERVE_STEP : olb::descriptors::FIELD_BASE<1> {};
struct BEFORE_BOUNDARY : olb::descriptors::FIELD_BASE<24> {};
struct FD_INPUT : olb::descriptors::FIELD_BASE<16> {};
}
