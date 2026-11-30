#include "system/bindings.h"
#include "system/input.h"

#include <algorithm>
#include <cctype>

#include "cpu/dispatch.h"
#include "cpu/stop.h"
#include "system/native.h"
#include "system/platform_state.h"

// Every native function the table registers, declared at global scope like the generated functions that call them.
// (Add `TTYD_NATIVE_DECLARE(symbol);` here, the definition in a src/system/bind_<family>.cpp, and a row below.)
TTYD_NATIVE_DECLARE(NvRmGpuDeviceChooseKind);
TTYD_NATIVE_DECLARE(_ZN2nn2fs10CreateFileEPKcl);
TTYD_NATIVE_DECLARE(_ZN2nn2fs10DeleteFileEPKc);
TTYD_NATIVE_DECLARE(_ZN2nn2fs11GetFileSizeEPlNS0_10FileHandleE);
TTYD_NATIVE_DECLARE(_ZN2nn2fs11SetFileSizeENS0_10FileHandleEl);
TTYD_NATIVE_DECLARE(_ZN2nn2fs12GetEntryTypeEPNS0_18DirectoryEntryTypeEPKc);
TTYD_NATIVE_DECLARE(_ZN2nn2fs13MountSaveDataEPKcRKNS_7account3UidE);
TTYD_NATIVE_DECLARE(_ZN2nn2fs13OpenDirectoryEPNS0_15DirectoryHandleEPKci);
TTYD_NATIVE_DECLARE(_ZN2nn2fs13ReadDirectoryEPlPNS0_14DirectoryEntryENS0_15DirectoryHandleEl);
TTYD_NATIVE_DECLARE(_ZN2nn2fs14CloseDirectoryENS0_15DirectoryHandleE);
TTYD_NATIVE_DECLARE(_ZN2nn2fs15CreateDirectoryEPKc);
TTYD_NATIVE_DECLARE(_ZN2nn2fs16GetFreeSpaceSizeEPlPKc);
TTYD_NATIVE_DECLARE(_ZN2nn2fs22GetDirectoryEntryCountEPlNS0_15DirectoryHandleE);
TTYD_NATIVE_DECLARE(_ZN2nn2fs22QueryMountRomCacheSizeEPm);
TTYD_NATIVE_DECLARE(_ZN2nn2fs6CommitEPKc);
TTYD_NATIVE_DECLARE(_ZN2nn2fs6detail18IsEnabledAccessLogEj);
TTYD_NATIVE_DECLARE(_ZN2nn2fs7UnmountEPKc);
TTYD_NATIVE_DECLARE(_ZN2nn2fs8MountRomEPKcPvm);
TTYD_NATIVE_DECLARE(_ZN2nn2fs8OpenFileEPNS0_10FileHandleEPKci);
TTYD_NATIVE_DECLARE(_ZN2nn2fs8ReadFileENS0_10FileHandleElPvm);
TTYD_NATIVE_DECLARE(_ZN2nn2fs8ReadFileEPmNS0_10FileHandleElPvm);
TTYD_NATIVE_DECLARE(_ZN2nn2fs9CloseFileENS0_10FileHandleE);
TTYD_NATIVE_DECLARE(_ZN2nn2fs9FlushFileENS0_10FileHandleE);
TTYD_NATIVE_DECLARE(_ZN2nn2fs9WriteFileENS0_10FileHandleElPKvmRKNS0_11WriteOptionE);
TTYD_NATIVE_DECLARE(_ZN2nn2lm10InitializeEv);
TTYD_NATIVE_DECLARE(_ZN2nn2oe10InitializeEv);
TTYD_NATIVE_DECLARE(_ZN2nn2oe15SetCpuBoostModeENS0_12CpuBoostModeE);
TTYD_NATIVE_DECLARE(_ZN2nn2oe16GetOperationModeEv);
TTYD_NATIVE_DECLARE(_ZN2nn2oe18GetDesiredLanguageEv);
TTYD_NATIVE_DECLARE(_ZN2nn2oe18GetPerformanceModeEv);
TTYD_NATIVE_DECLARE(_ZN2nn2oe20GetCurrentFocusStateEv);
TTYD_NATIVE_DECLARE(_ZN2nn2oe20SetFocusHandlingModeENS0_17FocusHandlingModeE);
TTYD_NATIVE_DECLARE(_ZN2nn2oe22PopNotificationMessageEv);
TTYD_NATIVE_DECLARE(_ZN2nn2oe24GetExpectedVolumeBalanceEPfS1_);
TTYD_NATIVE_DECLARE(_ZN2nn2oe24SetExpectedVolumeBalanceEff);
TTYD_NATIVE_DECLARE(_ZN2nn2oe25GetProgramTotalActiveTimeEv);
TTYD_NATIVE_DECLARE(_ZN2nn2oe27SetPerformanceConfigurationENS0_15PerformanceModeEi);
TTYD_NATIVE_DECLARE(_ZN2nn2oe28SetResumeNotificationEnabledEb);
TTYD_NATIVE_DECLARE(_ZN2nn2oe31EnterExitRequestHandlingSectionEv);
TTYD_NATIVE_DECLARE(_ZN2nn2oe31LeaveExitRequestHandlingSectionEv);
TTYD_NATIVE_DECLARE(_ZN2nn2oe37IsUserInactivityDetectionTimeExtendedEv);
TTYD_NATIVE_DECLARE(_ZN2nn2oe38SetUserInactivityDetectionTimeExtendedEb);
TTYD_NATIVE_DECLARE(_ZN2nn2oe42SetOperationModeChangedNotificationEnabledEb);
TTYD_NATIVE_DECLARE(_ZN2nn2oe44SetPerformanceModeChangedNotificationEnabledEb);
TTYD_NATIVE_DECLARE(_ZN2nn2os13FinalizeFiberEPNS0_9FiberTypeE);
TTYD_NATIVE_DECLARE(_ZN2nn2os17CreateSystemEventEPNS0_15SystemEventTypeENS0_14EventClearModeEb);
TTYD_NATIVE_DECLARE(_ZN2nn2os6detail20DispatchFiberContextEPPNS1_22FiberContextForHorizonES4_);
TTYD_NATIVE_DECLARE(_ZN2nn2vi10InitializeEv);
TTYD_NATIVE_DECLARE(_ZN2nn2vi11CreateLayerEPPNS0_5LayerEPNS0_7DisplayE);
TTYD_NATIVE_DECLARE(_ZN2nn2vi15GetNativeWindowEPPvPNS0_5LayerE);
TTYD_NATIVE_DECLARE(_ZN2nn2vi18OpenDefaultDisplayEPPNS0_7DisplayE);
TTYD_NATIVE_DECLARE(_ZN2nn3aoc10InitializeEv);
TTYD_NATIVE_DECLARE(_ZN2nn3err26InitializeContextWriterApiEv);
TTYD_NATIVE_DECLARE(_ZN2nn3hid12GetNpadStateEPNS0_16NpadFullKeyStateERKj);
TTYD_NATIVE_DECLARE(_ZN2nn3hid12GetNpadStateEPNS0_16NpadJoyDualStateERKj);
TTYD_NATIVE_DECLARE(_ZN2nn3hid12GetNpadStateEPNS0_17NpadHandheldStateERKj);
TTYD_NATIVE_DECLARE(_ZN2nn3hid14InitializeNpadEv);
TTYD_NATIVE_DECLARE(_ZN2nn3hid15GetNpadStyleSetERKj);
TTYD_NATIVE_DECLARE(_ZN2nn3hid18SetNpadJoyHoldTypeENS0_15NpadJoyHoldTypeE);
TTYD_NATIVE_DECLARE(_ZN2nn3hid22GetVibrationDeviceInfoEPNS0_19VibrationDeviceInfoERKNS0_21VibrationDeviceHandleE);
TTYD_NATIVE_DECLARE(_ZN2nn3hid22SetSupportedNpadIdTypeEPKjm);
TTYD_NATIVE_DECLARE(_ZN2nn3hid24SetSupportedNpadStyleSetENS_4util10BitFlagSetILi32ENS0_12NpadStyleTagEEE);
TTYD_NATIVE_DECLARE(_ZN2nn3hid25InitializeVibrationDeviceERKNS0_21VibrationDeviceHandleE);
TTYD_NATIVE_DECLARE(_ZN2nn3hid6detail19SendVibrationValuesEPKNS0_21VibrationDeviceHandleEPKNS0_14VibrationValueEi);
TTYD_NATIVE_DECLARE(_ZN2nn4pctl10InitializeEv);
TTYD_NATIVE_DECLARE(_ZN2nn4time10InitializeEv);
TTYD_NATIVE_DECLARE(_ZN2nn4time14ToCalendarTimeEPNS0_12CalendarTimeEPNS0_22CalendarAdditionalInfoERKNS0_9PosixTimeE);
TTYD_NATIVE_DECLARE(_ZN2nn4time23StandardUserSystemClock14GetCurrentTimeEPNS0_9PosixTimeE);
TTYD_NATIVE_DECLARE(_ZN2nn4time8FinalizeEv);
TTYD_NATIVE_DECLARE(_ZN2nn5audio12StopAudioOutEPNS0_8AudioOutE);
TTYD_NATIVE_DECLARE(_ZN2nn5audio13CloseAudioOutEPNS0_8AudioOutE);
TTYD_NATIVE_DECLARE(_ZN2nn5audio13StartAudioOutEPNS0_8AudioOutE);
TTYD_NATIVE_DECLARE(_ZN2nn5audio16GetAudioOutStateEPKNS0_8AudioOutE);
TTYD_NATIVE_DECLARE(_ZN2nn5audio17GetAudioOutVolumeEPKNS0_8AudioOutE);
TTYD_NATIVE_DECLARE(_ZN2nn5audio17SetAudioOutVolumeEPNS0_8AudioOutEf);
TTYD_NATIVE_DECLARE(_ZN2nn5audio17StopAudioRendererENS0_19AudioRendererHandleE);
TTYD_NATIVE_DECLARE(_ZN2nn5audio18StartAudioRendererENS0_19AudioRendererHandleE);
TTYD_NATIVE_DECLARE(_ZN2nn5audio19OpenDefaultAudioOutEPNS0_8AudioOutEPNS_2os11SystemEventERKNS0_17AudioOutParameterE);
TTYD_NATIVE_DECLARE(_ZN2nn5audio19OpenDefaultAudioOutEPNS0_8AudioOutERKNS0_17AudioOutParameterE);
TTYD_NATIVE_DECLARE(_ZN2nn5audio20AppendAudioOutBufferEPNS0_8AudioOutEPNS0_14AudioOutBufferE);
TTYD_NATIVE_DECLARE(_ZN2nn5audio22GetAudioOutBufferCountEPKNS0_8AudioOutE);
TTYD_NATIVE_DECLARE(_ZN2nn5audio25GetReleasedAudioOutBufferEPNS0_8AudioOutE);
TTYD_NATIVE_DECLARE(_ZN2nn5audio28GetAudioOutPlayedSampleCountEPKNS0_8AudioOutE);
TTYD_NATIVE_DECLARE(_ZN2nn5audio32CreateAudioRendererManagerByHipcEv);
TTYD_NATIVE_DECLARE(_ZN2nn5audio3dsp17SendCommandBufferEimmibm);
TTYD_NATIVE_DECLARE(_ZN2nn5audio3dsp4WaitEv);
TTYD_NATIVE_DECLARE(_ZN2nn5audio3dsp5StartEv);
TTYD_NATIVE_DECLARE(_ZN2nn5audio6server24AudioRenderSystemManager16InitializeUnsafeEv);
TTYD_NATIVE_DECLARE(_ZN2nn5audio6server24AudioRendererManagerImpl17AudioRendererImplD2Ev);
TTYD_NATIVE_DECLARE(_ZN2nn5audio6server6detail19ListAudioDeviceNameEPNS0_15AudioDeviceNameEij);
TTYD_NATIVE_DECLARE(_ZN2nn5audio6server6detail21GetActiveChannelCountEv);
TTYD_NATIVE_DECLARE(_ZN2nn5audio6server6detail24GetActiveAudioDeviceNameEPNS0_15AudioDeviceNameEj);
TTYD_NATIVE_DECLARE(_ZN2nn5audio6server6detail25ListAudioOutputDeviceNameEPNS0_15AudioDeviceNameEij);
TTYD_NATIVE_DECLARE(_ZN2nn5audio6server6detail26GetAudioDeviceOutputVolumeEPKNS0_15AudioDeviceNameERKNS_6applet20AppletResourceUserIdEj);
TTYD_NATIVE_DECLARE(_ZN2nn5audio6server6detail26SetAudioDeviceOutputVolumeEPKNS0_15AudioDeviceNameEfRKNS_6applet20AppletResourceUserIdEj);
TTYD_NATIVE_DECLARE(_ZN2nn5audio6server6detail27QueryAudioDeviceSystemEventEPjRKNS_6applet20AppletResourceUserIdE);
TTYD_NATIVE_DECLARE(_ZN2nn5audio6server6detail30GetActiveAudioOutputDeviceNameEPNS0_15AudioDeviceNameEj);
TTYD_NATIVE_DECLARE(_ZN2nn5audio6server6detail33GetAudioSystemMasterVolumeSettingEPKNS0_15AudioDeviceNameE);
TTYD_NATIVE_DECLARE(_ZN2nn5audio6server6detail38QueryAudioDeviceInputNotificationEventEPjRKNS_6applet20AppletResourceUserIdE);
TTYD_NATIVE_DECLARE(_ZN2nn5audio6server6detail39QueryAudioDeviceOutputNotificationEventEPjRKNS_6applet20AppletResourceUserIdE);
TTYD_NATIVE_DECLARE(_ZN2nn6crypto36GenerateCryptographicallyRandomBytesEPvm);
TTYD_NATIVE_DECLARE(_ZN2nn7account10InitializeEv);
TTYD_NATIVE_DECLARE(_ZN2nn7account22TryOpenPreselectedUserEPNS0_10UserHandleE);
TTYD_NATIVE_DECLARE(_ZN2nn8settings12LanguageCode4MakeENS0_8LanguageE);
TTYD_NATIVE_DECLARE(_ZN2nn8settings25GetAvailableLanguageCodesEPNS0_12LanguageCodeEi);
TTYD_NATIVE_DECLARE(_ZN2nv18InitializeGraphicsEPvm);
TTYD_NATIVE_DECLARE(_ZN2nv20SetGraphicsAllocatorEPFPvmmS0_EPFvS0_S0_EPFS0_S0_mS0_ES0_);
TTYD_NATIVE_DECLARE(_ZN5movie11SetCoreMaskEm);
TTYD_NATIVE_DECLARE(_ZN5movie12SetAllocatorEPFPvmmS0_EPFvS0_S0_EPFS0_S0_mS0_ES0_);
TTYD_NATIVE_DECLARE(_ZN5movie17GetThreadPriorityEv);
TTYD_NATIVE_DECLARE(_ZN5movie6Buffer12SetInt32DataEi);
TTYD_NATIVE_DECLARE(_ZN5movie6Buffer12SetInt64DataEl);
TTYD_NATIVE_DECLARE(_ZN5movie6Buffer13SetUint32DataEj);
TTYD_NATIVE_DECLARE(_ZN5movie6Buffer18SetDataAndCapacityEPvm);
TTYD_NATIVE_DECLARE(_ZN5movie6Buffer8SetRangeEii);
TTYD_NATIVE_DECLARE(_ZN5movie6BufferC1EPvm);
TTYD_NATIVE_DECLARE(_ZN5movie6BufferC1ERKS0_);
TTYD_NATIVE_DECLARE(_ZN5movie6BufferC1Em);
TTYD_NATIVE_DECLARE(_ZN5movie6BufferC1Ev);
TTYD_NATIVE_DECLARE(_ZN5movie6BufferD1Ev);
TTYD_NATIVE_DECLARE(_ZN5movie6BufferaSERKS0_);
TTYD_NATIVE_DECLARE(_ZN5movie7DecoderC1ENS_11DecoderTypeENS_19DecoderOutputFormatENS_11DecoderModeEi);
TTYD_NATIVE_DECLARE(_ZN5movie9ExtractorC1ENS_13ContainerTypeENS_9CacheSizeE);
TTYD_NATIVE_DECLARE(_ZN5movie9MediaDataC1Ev);
TTYD_NATIVE_DECLARE(_ZN5movie9MediaDataD1Ev);
TTYD_NATIVE_DECLARE(_ZNK5movie6Buffer12GetInt64DataEv);
TTYD_NATIVE_DECLARE(_ZNK5movie6Buffer13GetUint32DataEv);
TTYD_NATIVE_DECLARE(_ZNK5movie6Buffer4BaseEv);
TTYD_NATIVE_DECLARE(_ZNK5movie6Buffer4SizeEv);
TTYD_NATIVE_DECLARE(_ZNK5movie6Buffer6OffsetEv);
TTYD_NATIVE_DECLARE(_ZNK5movie6Buffer8CapacityEv);
TTYD_NATIVE_DECLARE(_ZNK5movie9MediaData10FindStringEPKcPS2_);
TTYD_NATIVE_DECLARE(_ZNK5movie9MediaData9FindInt32EPKcPi);
TTYD_NATIVE_DECLARE(nvnBootstrapLoader);

namespace ttyd {

namespace {

// One call counter per row, in row order (TTYD_NATIVE counts into it through binding_counter).
std::atomic<u64> g_counts[256];
constexpr int kFirstCounter = __COUNTER__ + 1;

// Sorted by symbol. Status IntentionallyEmpty rows need a row in knowledge/platform-bindings.tsv. TTYD_WRAP rows keep the translated
// function as well (the native code serves its own cases and runs the original for the rest).
#define TTYD_ROW(symbol, status) {#symbol, &bind_##symbol, BindingStatus::status, &g_counts[__COUNTER__ - kFirstCounter], false}
#define TTYD_WRAP(symbol) {#symbol, &bind_##symbol, BindingStatus::Implemented, &g_counts[__COUNTER__ - kFirstCounter], true}
const NativeBinding kBindings[] = {
    TTYD_ROW(NvRmGpuDeviceChooseKind, Implemented),
    TTYD_WRAP(_ZN2nn2fs10CreateFileEPKcl),
    TTYD_WRAP(_ZN2nn2fs10DeleteFileEPKc),
    TTYD_WRAP(_ZN2nn2fs11GetFileSizeEPlNS0_10FileHandleE),
    TTYD_WRAP(_ZN2nn2fs11SetFileSizeENS0_10FileHandleEl),
    TTYD_WRAP(_ZN2nn2fs12GetEntryTypeEPNS0_18DirectoryEntryTypeEPKc),
    TTYD_ROW(_ZN2nn2fs13MountSaveDataEPKcRKNS_7account3UidE, Implemented),
    TTYD_WRAP(_ZN2nn2fs13OpenDirectoryEPNS0_15DirectoryHandleEPKci),
    TTYD_WRAP(_ZN2nn2fs13ReadDirectoryEPlPNS0_14DirectoryEntryENS0_15DirectoryHandleEl),
    TTYD_WRAP(_ZN2nn2fs14CloseDirectoryENS0_15DirectoryHandleE),
    TTYD_WRAP(_ZN2nn2fs15CreateDirectoryEPKc),
    TTYD_WRAP(_ZN2nn2fs16GetFreeSpaceSizeEPlPKc),
    TTYD_WRAP(_ZN2nn2fs22GetDirectoryEntryCountEPlNS0_15DirectoryHandleE),
    TTYD_ROW(_ZN2nn2fs22QueryMountRomCacheSizeEPm, Implemented),
    TTYD_WRAP(_ZN2nn2fs6CommitEPKc),
    TTYD_ROW(_ZN2nn2fs6detail18IsEnabledAccessLogEj, IntentionallyEmpty),
    TTYD_WRAP(_ZN2nn2fs7UnmountEPKc),
    TTYD_ROW(_ZN2nn2fs8MountRomEPKcPvm, Implemented),
    TTYD_WRAP(_ZN2nn2fs8OpenFileEPNS0_10FileHandleEPKci),
    TTYD_WRAP(_ZN2nn2fs8ReadFileENS0_10FileHandleElPvm),
    TTYD_WRAP(_ZN2nn2fs8ReadFileEPmNS0_10FileHandleElPvm),
    TTYD_WRAP(_ZN2nn2fs9CloseFileENS0_10FileHandleE),
    TTYD_WRAP(_ZN2nn2fs9FlushFileENS0_10FileHandleE),
    TTYD_WRAP(_ZN2nn2fs9WriteFileENS0_10FileHandleElPKvmRKNS0_11WriteOptionE),
    TTYD_ROW(_ZN2nn2lm10InitializeEv, IntentionallyEmpty),
    TTYD_ROW(_ZN2nn2oe10InitializeEv, Implemented),
    TTYD_ROW(_ZN2nn2oe15SetCpuBoostModeENS0_12CpuBoostModeE, Implemented),
    TTYD_ROW(_ZN2nn2oe16GetOperationModeEv, Implemented),
    TTYD_ROW(_ZN2nn2oe18GetDesiredLanguageEv, Implemented),
    TTYD_ROW(_ZN2nn2oe18GetPerformanceModeEv, Implemented),
    TTYD_ROW(_ZN2nn2oe20GetCurrentFocusStateEv, Implemented),
    TTYD_ROW(_ZN2nn2oe20SetFocusHandlingModeENS0_17FocusHandlingModeE, Implemented),
    TTYD_ROW(_ZN2nn2oe22PopNotificationMessageEv, Implemented),
    TTYD_ROW(_ZN2nn2oe24GetExpectedVolumeBalanceEPfS1_, Implemented),
    TTYD_ROW(_ZN2nn2oe24SetExpectedVolumeBalanceEff, Implemented),
    TTYD_ROW(_ZN2nn2oe25GetProgramTotalActiveTimeEv, Implemented),
    TTYD_ROW(_ZN2nn2oe27SetPerformanceConfigurationENS0_15PerformanceModeEi, Implemented),
    TTYD_ROW(_ZN2nn2oe28SetResumeNotificationEnabledEb, Implemented),
    TTYD_ROW(_ZN2nn2oe31EnterExitRequestHandlingSectionEv, Implemented),
    TTYD_ROW(_ZN2nn2oe31LeaveExitRequestHandlingSectionEv, Implemented),
    TTYD_ROW(_ZN2nn2oe37IsUserInactivityDetectionTimeExtendedEv, Implemented),
    TTYD_ROW(_ZN2nn2oe38SetUserInactivityDetectionTimeExtendedEb, Implemented),
    TTYD_ROW(_ZN2nn2oe42SetOperationModeChangedNotificationEnabledEb, Implemented),
    TTYD_ROW(_ZN2nn2oe44SetPerformanceModeChangedNotificationEnabledEb, Implemented),
    TTYD_WRAP(_ZN2nn2os13FinalizeFiberEPNS0_9FiberTypeE),
    TTYD_WRAP(_ZN2nn2os17CreateSystemEventEPNS0_15SystemEventTypeENS0_14EventClearModeEb),
    TTYD_ROW(_ZN2nn2os6detail20DispatchFiberContextEPPNS1_22FiberContextForHorizonES4_, Implemented),
    TTYD_ROW(_ZN2nn2vi10InitializeEv, IntentionallyEmpty),
    TTYD_ROW(_ZN2nn2vi11CreateLayerEPPNS0_5LayerEPNS0_7DisplayE, Implemented),
    TTYD_ROW(_ZN2nn2vi15GetNativeWindowEPPvPNS0_5LayerE, Implemented),
    TTYD_ROW(_ZN2nn2vi18OpenDefaultDisplayEPPNS0_7DisplayE, Implemented),
    TTYD_ROW(_ZN2nn3aoc10InitializeEv, IntentionallyEmpty),
    TTYD_ROW(_ZN2nn3err26InitializeContextWriterApiEv, Implemented),
    TTYD_ROW(_ZN2nn3hid12GetNpadStateEPNS0_16NpadFullKeyStateERKj, Implemented),
    TTYD_ROW(_ZN2nn3hid12GetNpadStateEPNS0_16NpadJoyDualStateERKj, Implemented),
    TTYD_ROW(_ZN2nn3hid12GetNpadStateEPNS0_17NpadHandheldStateERKj, Implemented),
    TTYD_ROW(_ZN2nn3hid14InitializeNpadEv, Implemented),
    TTYD_ROW(_ZN2nn3hid15GetNpadStyleSetERKj, Implemented),
    TTYD_ROW(_ZN2nn3hid18SetNpadJoyHoldTypeENS0_15NpadJoyHoldTypeE, Implemented),
    TTYD_ROW(_ZN2nn3hid22GetVibrationDeviceInfoEPNS0_19VibrationDeviceInfoERKNS0_21VibrationDeviceHandleE, Implemented),
    TTYD_ROW(_ZN2nn3hid22SetSupportedNpadIdTypeEPKjm, Implemented),
    TTYD_ROW(_ZN2nn3hid24SetSupportedNpadStyleSetENS_4util10BitFlagSetILi32ENS0_12NpadStyleTagEEE, Implemented),
    TTYD_ROW(_ZN2nn3hid25InitializeVibrationDeviceERKNS0_21VibrationDeviceHandleE, Implemented),
    TTYD_ROW(_ZN2nn3hid6detail19SendVibrationValuesEPKNS0_21VibrationDeviceHandleEPKNS0_14VibrationValueEi, Implemented),
    TTYD_ROW(_ZN2nn4pctl10InitializeEv, IntentionallyEmpty),
    TTYD_ROW(_ZN2nn4time10InitializeEv, Implemented),
    TTYD_ROW(_ZN2nn4time14ToCalendarTimeEPNS0_12CalendarTimeEPNS0_22CalendarAdditionalInfoERKNS0_9PosixTimeE, Implemented),
    TTYD_ROW(_ZN2nn4time23StandardUserSystemClock14GetCurrentTimeEPNS0_9PosixTimeE, Implemented),
    TTYD_ROW(_ZN2nn4time8FinalizeEv, Implemented),
    TTYD_ROW(_ZN2nn5audio12StopAudioOutEPNS0_8AudioOutE, Implemented),
    TTYD_ROW(_ZN2nn5audio13CloseAudioOutEPNS0_8AudioOutE, Implemented),
    TTYD_ROW(_ZN2nn5audio13StartAudioOutEPNS0_8AudioOutE, Implemented),
    TTYD_ROW(_ZN2nn5audio16GetAudioOutStateEPKNS0_8AudioOutE, Implemented),
    TTYD_ROW(_ZN2nn5audio17GetAudioOutVolumeEPKNS0_8AudioOutE, Implemented),
    TTYD_ROW(_ZN2nn5audio17SetAudioOutVolumeEPNS0_8AudioOutEf, Implemented),
    TTYD_WRAP(_ZN2nn5audio17StopAudioRendererENS0_19AudioRendererHandleE),
    TTYD_WRAP(_ZN2nn5audio18StartAudioRendererENS0_19AudioRendererHandleE),
    TTYD_ROW(_ZN2nn5audio19OpenDefaultAudioOutEPNS0_8AudioOutEPNS_2os11SystemEventERKNS0_17AudioOutParameterE, Implemented),
    TTYD_ROW(_ZN2nn5audio19OpenDefaultAudioOutEPNS0_8AudioOutERKNS0_17AudioOutParameterE, Implemented),
    TTYD_ROW(_ZN2nn5audio20AppendAudioOutBufferEPNS0_8AudioOutEPNS0_14AudioOutBufferE, Implemented),
    TTYD_ROW(_ZN2nn5audio22GetAudioOutBufferCountEPKNS0_8AudioOutE, Implemented),
    TTYD_ROW(_ZN2nn5audio25GetReleasedAudioOutBufferEPNS0_8AudioOutE, Implemented),
    TTYD_ROW(_ZN2nn5audio28GetAudioOutPlayedSampleCountEPKNS0_8AudioOutE, Implemented),
    TTYD_ROW(_ZN2nn5audio32CreateAudioRendererManagerByHipcEv, Implemented),
    TTYD_ROW(_ZN2nn5audio3dsp17SendCommandBufferEimmibm, Implemented),
    TTYD_ROW(_ZN2nn5audio3dsp4WaitEv, Implemented),
    TTYD_ROW(_ZN2nn5audio3dsp5StartEv, Implemented),
    TTYD_ROW(_ZN2nn5audio6server24AudioRenderSystemManager16InitializeUnsafeEv, Implemented),
    TTYD_WRAP(_ZN2nn5audio6server24AudioRendererManagerImpl17AudioRendererImplD2Ev),
    TTYD_ROW(_ZN2nn5audio6server6detail19ListAudioDeviceNameEPNS0_15AudioDeviceNameEij, Implemented),
    TTYD_ROW(_ZN2nn5audio6server6detail21GetActiveChannelCountEv, Implemented),
    TTYD_ROW(_ZN2nn5audio6server6detail24GetActiveAudioDeviceNameEPNS0_15AudioDeviceNameEj, Implemented),
    TTYD_ROW(_ZN2nn5audio6server6detail25ListAudioOutputDeviceNameEPNS0_15AudioDeviceNameEij, Implemented),
    TTYD_ROW(_ZN2nn5audio6server6detail26GetAudioDeviceOutputVolumeEPKNS0_15AudioDeviceNameERKNS_6applet20AppletResourceUserIdEj, Implemented),
    TTYD_ROW(_ZN2nn5audio6server6detail26SetAudioDeviceOutputVolumeEPKNS0_15AudioDeviceNameEfRKNS_6applet20AppletResourceUserIdEj, Implemented),
    TTYD_ROW(_ZN2nn5audio6server6detail27QueryAudioDeviceSystemEventEPjRKNS_6applet20AppletResourceUserIdE, Implemented),
    TTYD_ROW(_ZN2nn5audio6server6detail30GetActiveAudioOutputDeviceNameEPNS0_15AudioDeviceNameEj, Implemented),
    TTYD_ROW(_ZN2nn5audio6server6detail33GetAudioSystemMasterVolumeSettingEPKNS0_15AudioDeviceNameE, Implemented),
    TTYD_ROW(_ZN2nn5audio6server6detail38QueryAudioDeviceInputNotificationEventEPjRKNS_6applet20AppletResourceUserIdE, Implemented),
    TTYD_ROW(_ZN2nn5audio6server6detail39QueryAudioDeviceOutputNotificationEventEPjRKNS_6applet20AppletResourceUserIdE, Implemented),
    TTYD_ROW(_ZN2nn6crypto36GenerateCryptographicallyRandomBytesEPvm, Implemented),
    TTYD_ROW(_ZN2nn7account10InitializeEv, Implemented),
    TTYD_ROW(_ZN2nn7account22TryOpenPreselectedUserEPNS0_10UserHandleE, Implemented),
    TTYD_ROW(_ZN2nn8settings12LanguageCode4MakeENS0_8LanguageE, Implemented),
    TTYD_ROW(_ZN2nn8settings25GetAvailableLanguageCodesEPNS0_12LanguageCodeEi, Implemented),
    TTYD_ROW(_ZN2nv18InitializeGraphicsEPvm, IntentionallyEmpty),
    TTYD_ROW(_ZN2nv20SetGraphicsAllocatorEPFPvmmS0_EPFvS0_S0_EPFS0_S0_mS0_ES0_, IntentionallyEmpty),
    TTYD_ROW(_ZN5movie11SetCoreMaskEm, IntentionallyEmpty),
    TTYD_ROW(_ZN5movie12SetAllocatorEPFPvmmS0_EPFvS0_S0_EPFS0_S0_mS0_ES0_, Implemented),
    TTYD_ROW(_ZN5movie17GetThreadPriorityEv, Implemented),
    TTYD_ROW(_ZN5movie6Buffer12SetInt32DataEi, Implemented),
    TTYD_ROW(_ZN5movie6Buffer12SetInt64DataEl, Implemented),
    TTYD_ROW(_ZN5movie6Buffer13SetUint32DataEj, Implemented),
    TTYD_ROW(_ZN5movie6Buffer18SetDataAndCapacityEPvm, Implemented),
    TTYD_ROW(_ZN5movie6Buffer8SetRangeEii, Implemented),
    TTYD_ROW(_ZN5movie6BufferC1EPvm, Implemented),
    TTYD_ROW(_ZN5movie6BufferC1ERKS0_, Implemented),
    TTYD_ROW(_ZN5movie6BufferC1Em, Implemented),
    TTYD_ROW(_ZN5movie6BufferC1Ev, Implemented),
    TTYD_ROW(_ZN5movie6BufferD1Ev, Implemented),
    TTYD_ROW(_ZN5movie6BufferaSERKS0_, Implemented),
    TTYD_ROW(_ZN5movie7DecoderC1ENS_11DecoderTypeENS_19DecoderOutputFormatENS_11DecoderModeEi, Implemented),
    TTYD_ROW(_ZN5movie9ExtractorC1ENS_13ContainerTypeENS_9CacheSizeE, Implemented),
    TTYD_ROW(_ZN5movie9MediaDataC1Ev, Implemented),
    TTYD_ROW(_ZN5movie9MediaDataD1Ev, Implemented),
    TTYD_ROW(_ZNK5movie6Buffer12GetInt64DataEv, Implemented),
    TTYD_ROW(_ZNK5movie6Buffer13GetUint32DataEv, Implemented),
    TTYD_ROW(_ZNK5movie6Buffer4BaseEv, Implemented),
    TTYD_ROW(_ZNK5movie6Buffer4SizeEv, Implemented),
    TTYD_ROW(_ZNK5movie6Buffer6OffsetEv, Implemented),
    TTYD_ROW(_ZNK5movie6Buffer8CapacityEv, Implemented),
    TTYD_ROW(_ZNK5movie9MediaData10FindStringEPKcPS2_, Implemented),
    TTYD_ROW(_ZNK5movie9MediaData9FindInt32EPKcPi, Implemented),
    TTYD_ROW(nvnBootstrapLoader, Implemented),
    {nullptr, nullptr, BindingStatus::Implemented, nullptr, false},  // end marker
};
constexpr size_t kBindingCount = sizeof(kBindings) / sizeof(kBindings[0]) - 1;
static_assert(kBindingCount <= 256, "grow g_counts");

}  // namespace

std::atomic<u64>& binding_counter(std::string_view symbol) {
    static std::atomic<u64> spare{0};
    for (const NativeBinding& b : native_bindings())
        if (symbol == b.symbol) return *b.calls;
    return spare;
}

namespace {
std::atomic<u64> g_first_order[256];  // per row: 1 + how many bindings were first used before it
std::atomic<u64> g_first_sequence{0};
}  // namespace

void binding_first_call(std::atomic<u64>& calls) {
    if (&calls >= g_counts && &calls < g_counts + 256) g_first_order[&calls - g_counts].store(++g_first_sequence, std::memory_order_relaxed);
}

u64 binding_first_call_order(const NativeBinding& binding) {
    return binding.calls >= g_counts && binding.calls < g_counts + 256 ? g_first_order[binding.calls - g_counts].load(std::memory_order_relaxed) : 0;
}

void platform_report(JsonWriter& json) {
    json.key("platform").begin_object();
    const PlatformConfig& config = platform_config();
    json.field("language", config.language).field("region", region_name(config.region())).field("mode", config.docked ? "docked" : "handheld");
    json.field("user_id", std::format("0x{:016x}{:016x}", config.user_id[0], config.user_id[1]));
    oe_report(json);
    time_report(json);
    csrng_report(json);
    account_report(json);
    nv_report(json);
    vi_report(json);
    audio_report(json);
    movie_report(json);
    hid_report(json);
    input_report(json);
    fs_report(json);
    json.end_object();
}

std::span<const NativeBinding> native_bindings() { return {kBindings, kBindingCount}; }

const NativeBinding* find_native_binding(std::string_view symbol) {
    for (const NativeBinding& b : native_bindings())
        if (symbol == b.symbol) return &b;
    return nullptr;
}

std::set<std::string> native_binding_symbols() {
    std::set<std::string> out;
    for (const NativeBinding& b : native_bindings()) out.insert(b.symbol);
    return out;
}

std::set<std::string> native_binding_wrappers() {
    std::set<std::string> out;
    for (const NativeBinding& b : native_bindings())
        if (b.wraps_original) out.insert(b.symbol);
    return out;
}

u64 original_address(std::string_view symbol) {
    const GuestTables* tables = tables_installed();
    if (!tables) return 0;
    for (size_t i = 0; i < tables->symbol_count; ++i)
        if (symbol == tables->symbols[i].name) return tables->symbols[i].address | kOriginalAlias;
    return 0;
}

void call_original(Context& c, u64 address) {
    const GuestFn fn = address ? dispatch_find(address) : nullptr;
    if (!fn) guest_stop(c, StopReason::DispatchMiss, c.x[30], address, "a wrapper's translated original is missing (generate again)");
    FpScope fp(c, FpDomain::Guest);
    fn(c);
}

std::string symbol_readable(std::string_view s) {
    if (!s.starts_with("_ZN")) return std::string(s);
    size_t i = 3;
    std::string out;
    while (i < s.size() && (s[i] == 'K' || s[i] == 'V' || s[i] == 'r')) ++i;  // const, volatile, restrict on a member function
    if (s.compare(i, 2, "St") == 0) {  // the std:: abbreviation
        out = "std";
        i += 2;
    }
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
        size_t length = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) length = length * 10 + static_cast<size_t>(s[i++] - '0');
        if (i + length > s.size()) break;
        if (!out.empty()) out += "::";
        out.append(s.substr(i, length));
        i += length;
    }
    if (i + 1 < s.size() && (s[i] == 'C' || s[i] == 'D') && std::isdigit(static_cast<unsigned char>(s[i + 1]))) out += s[i] == 'C' ? "::{ctor}" : "::{dtor}";
    return out.empty() ? std::string(s) : out;
}

std::string symbol_family(std::string_view symbol) {
    if (symbol.starts_with("_ZN")) {
        const std::string readable = symbol_readable(symbol);
        const size_t first = readable.find("::");
        if (first == std::string::npos) return readable;
        if (readable.compare(0, first, "nn") == 0) {
            const size_t second = readable.find("::", first + 2);
            return second == std::string::npos ? "nn" : readable.substr(0, second);
        }
        return readable.substr(0, first);
    }
    if (symbol.starts_with("_Z")) return "c++";
    if (symbol.starts_with("nvn")) return "nvn";
    if (symbol.starts_with("nnos") || symbol.starts_with("nnfs") || symbol.starts_with("nn")) return "nn(c)";
    return "c";
}

u64 guest_call(Context& c, u64 target, std::initializer_list<u64> args) {
    const GuestFn fn = dispatch_find(target);
    if (!fn) guest_stop(c, StopReason::DispatchMiss, c.x[30], target, "a native function called a guest address that is not a function");
    unsigned i = 0;
    for (const u64 a : args) c.x[i++] = a;
    c.x[30] = runtime_entry_address(0);
    FpScope fp(c, FpDomain::Guest);
    fn(c);
    return c.x[0];
}

}  // namespace ttyd
