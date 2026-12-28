// The grammar compile helper program (constraint_helper.h) as bytes in the engine library. The Makefile passes the
// path of the built helper as GRAMMAR_HELPER_PATH.
#ifdef __APPLE__  // The host tests also run on macOS.
#define crucible_grammar_helper_image_begin _crucible_grammar_helper_image_begin
#define crucible_grammar_helper_image_end _crucible_grammar_helper_image_end
  .section __TEXT,__const
#else
  .section .rodata
#endif
  .balign 64
  .globl crucible_grammar_helper_image_begin
crucible_grammar_helper_image_begin:
  .incbin GRAMMAR_HELPER_PATH
  .globl crucible_grammar_helper_image_end
crucible_grammar_helper_image_end:
#ifndef __APPLE__
  .section .note.GNU-stack,"",@progbits
#endif
