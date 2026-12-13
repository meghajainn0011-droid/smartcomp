; SmartComp Native x86-64 AVX2+FMA Perception & Math Kernels (SysV ABI)
; Assemble: nasm -f elf64 fast_vision.asm -o fast_vision.o
;
; Exports:
;   void fast_bgra_to_small_gray_avx2(const uint8_t *src_bgra, uint8_t *dst_bgr,
;                                     uint8_t *dst_gray, int32_t src_w,
;                                     int32_t src_h, int32_t src_stride);
;   int32_t fast_tile_diff_avx2(const uint8_t *cur_gray, const uint8_t *prev_gray,
;                               int32_t w, int32_t h, const int32_t *params,
;                               uint8_t *out_mask);
;   int32_t fast_pill_mask_avx2(const uint8_t *bgr, int32_t w, int32_t h,
;                               uint8_t *out_grid);
;   int32_t fast_sobel_mask_avx2(const uint8_t *gray, int32_t w, int32_t h,
;                                uint8_t *out_grid);
;   int64_t fast_frame_stats_avx2(const uint8_t *cur, const uint8_t *prev,
;                                 int32_t len, int64_t *out_luma_sum,
;                                 int64_t *out_diff_px);
;   float fast_dot_f32_avx2(const float *a, const float *b, int32_t n);

default rel
bits 64

section .rodata
align 32
shuf_pair0:
    db 0,1,2, 4,5,6, 8,9,10, 12,13,14, 0x80,0x80,0x80,0x80
shuf_pair1:
    db 0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80, 0x80,0x80,0x80,0x80, 0,1,2,3

section .text
global fast_bgra_to_small_gray_avx2
global fast_tile_diff_avx2
global fast_pill_mask_avx2
global fast_sobel_mask_avx2
global fast_frame_stats_avx2
global fast_dot_f32_avx2

; ---------------------------------------------------------------------------
; fast_bgra_to_small_gray_avx2
; 2x2 box-filter downscale (src_bgra -> dst_bgr + dst_gray BT.601 integer)
; ---------------------------------------------------------------------------
fast_bgra_to_small_gray_avx2:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    cmp ecx, 2
    jl .done_bgra
    cmp r8d, 2
    jl .done_bgra

    mov r10d, ecx
    shr r10d, 1               ; r10d = dst_w = src_w / 2
    mov r11d, r8d
    shr r11d, 1               ; r11d = dst_h = src_h / 2
    movsxd r9, r9d            ; r9 = src_stride (64-bit)
    lea r12, [r9 * 2]         ; r12 = 2 * src_stride

    xor r13d, r13d            ; row counter y = 0 .. dst_h - 1
.row_loop_bgra:
    cmp r13d, r11d
    jge .done_bgra

    mov r14, rdi              ; row0 = src_bgra
    lea r15, [rdi + r9]       ; row1 = src_bgra + stride
    xor ebx, ebx              ; col x = 0 .. dst_w - 1

.simd_col_bgra:
    mov eax, r10d
    sub eax, ebx
    cmp eax, 8
    jl .scalar_col_bgra

    vmovdqu ymm0, [r14]
    vpavgb ymm0, ymm0, [r15]
    vmovdqu ymm1, [r14 + 32]
    vpavgb ymm1, ymm1, [r15 + 32]

    vextracti128 xmm2, ymm0, 0
    vextracti128 xmm3, ymm0, 1

    vpshufd xmm4, xmm2, 0b10_00_10_00
    vpshufd xmm5, xmm2, 0b11_01_11_01
    vpavgb xmm4, xmm4, xmm5

    vpshufd xmm6, xmm3, 0b10_00_10_00
    vpshufd xmm7, xmm3, 0b11_01_11_01
    vpavgb xmm6, xmm6, xmm7

    vpunpcklqdq xmm2, xmm4, xmm6

    vextracti128 xmm4, ymm1, 0
    vextracti128 xmm5, ymm1, 1
    vpshufd xmm6, xmm4, 0b10_00_10_00
    vpshufd xmm7, xmm4, 0b11_01_11_01
    vpavgb xmm6, xmm6, xmm7
    vpshufd xmm4, xmm5, 0b10_00_10_00
    vpshufd xmm5, xmm5, 0b11_01_11_01
    vpavgb xmm4, xmm4, xmm5
    vpunpcklqdq xmm3, xmm6, xmm4

    vpshufb xmm4, xmm2, [shuf_pair0]
    vmovq [rsi], xmm4
    vpextrd eax, xmm4, 2
    mov [rsi + 8], eax

    vpshufb xmm5, xmm3, [shuf_pair0]
    vmovq [rsi + 12], xmm5
    vpextrd eax, xmm5, 2
    mov [rsi + 20], eax

    vinserti128 ymm2, ymm2, xmm3, 1
    vpxor ymm7, ymm7, ymm7
    vpunpcklbw ymm4, ymm2, ymm7
    vpunpckhbw ymm5, ymm2, ymm7

    mov eax, (150 << 16) | 29
    vmovd xmm6, eax
    mov eax, (0 << 16) | 77
    vpinsrd xmm6, xmm6, eax, 1
    vpshufd xmm6, xmm6, 0b01_00_01_00
    vinserti128 ymm6, ymm6, xmm6, 1

    vpmaddwd ymm4, ymm4, ymm6
    vpmaddwd ymm5, ymm5, ymm6
    vphaddd ymm4, ymm4, ymm5
    vpsrld ymm4, ymm4, 8
    vpackusdw ymm4, ymm4, ymm7
    vpackuswb ymm4, ymm4, ymm7
    vextracti128 xmm5, ymm4, 1
    vpextrd eax, xmm4, 0
    mov [rdx], eax
    vpextrd eax, xmm5, 0
    mov [rdx + 4], eax

    add r14, 64
    add r15, 64
    add rsi, 24
    add rdx, 8
    add ebx, 8
    jmp .simd_col_bgra

.scalar_col_bgra:
    cmp ebx, r10d
    jge .next_row_bgra
    movzx eax, byte [r14]
    movzx ebp, byte [r14 + 4]
    add eax, ebp
    movzx ebp, byte [r15]
    add eax, ebp
    movzx ebp, byte [r15 + 4]
    add eax, ebp
    add eax, 2
    shr eax, 2
    mov [rsi], al
    imul ebp, eax, 29

    movzx eax, byte [r14 + 1]
    push rbx
    movzx ebx, byte [r14 + 5]
    add eax, ebx
    movzx ebx, byte [r15 + 1]
    add eax, ebx
    movzx ebx, byte [r15 + 5]
    add eax, ebx
    pop rbx
    add eax, 2
    shr eax, 2
    mov [rsi + 1], al
    imul eax, eax, 150
    add ebp, eax

    movzx eax, byte [r14 + 2]
    push rbx
    movzx ebx, byte [r14 + 6]
    add eax, ebx
    movzx ebx, byte [r15 + 2]
    add eax, ebx
    movzx ebx, byte [r15 + 6]
    add eax, ebx
    pop rbx
    add eax, 2
    shr eax, 2
    mov [rsi + 2], al
    imul eax, eax, 77
    add ebp, eax
    shr ebp, 8
    mov [rdx], bpl

    add r14, 8
    add r15, 8
    add rsi, 3
    inc rdx
    inc ebx
    jmp .scalar_col_bgra

.next_row_bgra:
    add rdi, r12
    inc r13d
    jmp .row_loop_bgra

.done_bgra:
    vzeroupper
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret


; ---------------------------------------------------------------------------
; fast_tile_diff_avx2
; Exact unsigned absdiff > pixel_delta count across tiles using AVX2+popcnt
; ---------------------------------------------------------------------------
fast_tile_diff_avx2:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48

    mov [rsp], rdi
    mov [rsp + 8], rsi
    mov r12d, edx
    mov r13d, ecx
    mov [rsp + 16], r9
    mov eax, [r8]
    mov [rsp + 24], eax
    mov eax, [r8 + 4]
    mov [rsp + 28], eax
    mov eax, [r8 + 8]
    vmovd xmm0, eax
    vpbroadcastb ymm0, xmm0
    mov eax, [r8 + 12]
    mov [rsp + 32], eax
    mov dword [rsp + 36], 0
    vpxor ymm7, ymm7, ymm7

    mov eax, r12d
    xor edx, edx
    div dword [rsp + 24]
    mov r14d, eax
    mov eax, r13d
    xor edx, edx
    div dword [rsp + 28]
    mov r15d, eax

    xor ebx, ebx
.tile_r_loop:
    cmp ebx, [rsp + 28]
    jge .tile_done
    xor ebp, ebp
.tile_c_loop:
    cmp ebp, [rsp + 24]
    jge .tile_next_r

    mov eax, ebx
    imul eax, r15d
    imul eax, r12d
    mov edx, ebp
    imul edx, r14d
    add eax, edx
    movsxd rax, eax

    mov r8, [rsp]
    add r8, rax
    mov r9, [rsp + 8]
    add r9, rax

    xor r10d, r10d
    xor r11d, r11d

.tile_y_loop:
    cmp r11d, r15d
    jge .tile_finish

    xor ecx, ecx
.tile_x_avx2:
    mov eax, r14d
    sub eax, ecx
    cmp eax, 32
    jl .tile_x_sse

    vmovdqu ymm1, [r8 + rcx]
    vmovdqu ymm2, [r9 + rcx]
    vpmaxub ymm3, ymm1, ymm2
    vpminub ymm4, ymm1, ymm2
    vpsubusb ymm3, ymm3, ymm4
    vpsubusb ymm3, ymm3, ymm0
    vpcmpeqb ymm3, ymm3, ymm7
    vpmovmskb eax, ymm3
    not eax
    popcnt eax, eax
    add r10d, eax
    add rcx, 32
    jmp .tile_x_avx2

.tile_x_sse:
    mov eax, r14d
    sub eax, ecx
    cmp eax, 16
    jl .tile_x_scalar

    vmovdqu xmm1, [r8 + rcx]
    vmovdqu xmm2, [r9 + rcx]
    vpmaxub xmm3, xmm1, xmm2
    vpminub xmm4, xmm1, xmm2
    vpsubusb xmm3, xmm3, xmm4
    vpsubusb xmm3, xmm3, xmm0
    vpcmpeqb xmm3, xmm3, xmm7
    vpmovmskb eax, xmm3
    xor eax, 0xFFFF
    popcnt eax, eax
    add r10d, eax
    add rcx, 16
    jmp .tile_x_sse

.tile_x_scalar:
    cmp ecx, r14d
    jge .tile_next_y
    movzx eax, byte [r8 + rcx]
    movzx edx, byte [r9 + rcx]
    sub eax, edx
    jge .pos_diff
    neg eax
.pos_diff:
    vpextrb edx, xmm0, 0
    cmp eax, edx
    jle .no_inc_px
    inc r10d
.no_inc_px:
    inc ecx
    jmp .tile_x_scalar

.tile_next_y:
    movsxd rax, r12d
    add r8, rax
    add r9, rax
    inc r11d
    jmp .tile_y_loop

.tile_finish:
    mov eax, ebx
    imul eax, [rsp + 24]
    add eax, ebp
    mov r8, [rsp + 16]
    cmp r10d, [rsp + 32]
    jle .tile_zero
    mov byte [r8 + rax], 1
    inc dword [rsp + 36]
    jmp .tile_inc_c
.tile_zero:
    mov byte [r8 + rax], 0
.tile_inc_c:
    inc ebp
    jmp .tile_c_loop

.tile_next_r:
    inc ebx
    jmp .tile_r_loop

.tile_done:
    mov eax, [rsp + 36]
    vzeroupper
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret


; ---------------------------------------------------------------------------
; fast_pill_mask_avx2(const uint8_t *bgr, int32_t w, int32_t h, uint8_t *out_grid)
; 1=blue CTA, 2=bright light pill, 3=green CTA
; ---------------------------------------------------------------------------
fast_pill_mask_avx2:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r8d, esi
    shr r8d, 3
    mov r9d, edx
    shr r9d, 3
    imul r10d, esi, 3
    shl r10d, 3
    imul r11d, esi, 12
    add r11, rdi

    xor r12d, r12d
    mov r15, rcx
.pill_y:
    cmp r12d, r9d
    jge .pill_done
    lea r13, [r11 + 12]
    xor r14d, r14d
.pill_x:
    cmp r14d, r8d
    jge .pill_next_y

    movzx eax, byte [r13]
    movzx ebx, byte [r13 + 1]
    movzx edx, byte [r13 + 2]

    cmp eax, 175
    jl .chk_bright
    mov esi, eax
    sub esi, edx
    cmp esi, 70
    jl .chk_bright
    mov byte [r15], 1
    jmp .pill_adv

.chk_bright:
    cmp eax, 215
    jl .chk_green
    cmp ebx, 215
    jl .chk_green
    cmp edx, 215
    jl .chk_green
    mov byte [r15], 2
    jmp .pill_adv

.chk_green:
    cmp ebx, 150
    jl .pill_none
    mov esi, ebx
    sub esi, edx
    cmp esi, 55
    jl .pill_none
    mov esi, ebx
    sub esi, eax
    cmp esi, 35
    jl .pill_none
    mov byte [r15], 3
    jmp .pill_adv

.pill_none:
    mov byte [r15], 0
.pill_adv:
    inc r15
    add r13, 24
    inc r14d
    jmp .pill_x

.pill_next_y:
    movsxd rax, r10d
    add r11, rax
    inc r12d
    jmp .pill_y

.pill_done:
    mov eax, r8d
    imul eax, r9d
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret


; ---------------------------------------------------------------------------
; fast_sobel_mask_avx2(const uint8_t *gray, int32_t w, int32_t h, uint8_t *out_grid)
; Scans 8x8 blocks with AVX2 horizontal/vertical gradient detection to find
; outlined buttons, inputs, checkboxes, and dialogs (marks cell = 4 if strong edge)
; ---------------------------------------------------------------------------
fast_sobel_mask_avx2:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    ; rdi=gray, esi=w, edx=h, rcx=out_grid
    mov r8d, esi
    shr r8d, 3                ; gw = w / 8
    mov r9d, edx
    shr r9d, 3                ; gh = h / 8
    cmp r8d, 3
    jl .sobel_ret0
    cmp r9d, 3
    jl .sobel_ret0

    movsxd r10, esi           ; r10 = w (stride)
    mov eax, 36
    vmovd xmm6, eax
    vpbroadcastb ymm6, xmm6   ; edge threshold = 36
    vpxor ymm7, ymm7, ymm7

    mov r12d, 1               ; gy = 1 .. gh - 2
.sobel_y:
    lea eax, [r9d - 1]
    cmp r12d, eax
    jge .sobel_done

    ; Sample 4 evenly-spaced rows per 8px band: y0=gy*8, y2=gy*8+2, y4=gy*8+4, y6=gy*8+6
    mov eax, r12d
    shl eax, 3
    imul rax, r10
    lea rbx, [rdi + rax]      ; rbx = row y0 (gy*8)
    lea r11, [rbx + r10*2]    ; r11 = row y2 (gy*8 + 2)
    lea rbp, [r11 + r10*2]    ; rbp = row y4 (gy*8 + 4)
    lea r13, [rbp + r10*2]    ; r13 = row y6 (gy*8 + 6)

    mov eax, r12d
    imul eax, r8d
    lea r15, [rcx + rax]      ; r15 = out_grid row

    mov r14d, 1               ; gx = 1 .. gw - 2
.sobel_x_avx2:
    lea eax, [r8d - 1]
    sub eax, r14d
    cmp eax, 4                ; 4 cells * 8px = 32 bytes
    jl .sobel_x_scalar

    mov eax, r14d
    shl eax, 3                ; byte offset x = gx * 8
    ; Horizontal gradients on y2 and y4 (max)
    vmovdqu ymm0, [r11 + rax - 1]
    vmovdqu ymm1, [r11 + rax + 1]
    vpmaxub ymm2, ymm0, ymm1
    vpminub ymm3, ymm0, ymm1
    vpsubusb ymm2, ymm2, ymm3 ; horiz edge on y2

    vmovdqu ymm0, [rbp + rax - 1]
    vmovdqu ymm1, [rbp + rax + 1]
    vpmaxub ymm4, ymm0, ymm1
    vpminub ymm5, ymm0, ymm1
    vpsubusb ymm4, ymm4, ymm5 ; horiz edge on y4
    vpmaxub ymm2, ymm2, ymm4  ; best horizontal gradient

    ; Vertical gradients: max(|y2-y0|, |y4-y2|, |y6-y4|) catches any >=2px edge in band
    vmovdqu ymm0, [rbx + rax]
    vmovdqu ymm1, [r11 + rax]
    vpmaxub ymm3, ymm0, ymm1
    vpminub ymm4, ymm0, ymm1
    vpsubusb ymm3, ymm3, ymm4 ; |y2 - y0|

    vmovdqu ymm5, [rbp + rax]
    vpmaxub ymm4, ymm1, ymm5
    vpminub ymm0, ymm1, ymm5
    vpsubusb ymm4, ymm4, ymm0 ; |y4 - y2|
    vpmaxub ymm3, ymm3, ymm4

    vmovdqu ymm0, [r13 + rax]
    vpmaxub ymm4, ymm5, ymm0
    vpminub ymm1, ymm5, ymm0
    vpsubusb ymm4, ymm4, ymm1 ; |y6 - y4|
    vpmaxub ymm3, ymm3, ymm4

    vpaddusb ymm2, ymm2, ymm3
    vpsubusb ymm2, ymm2, ymm6 ; > 0 iff edge > 36
    vpcmpeqb ymm2, ymm2, ymm7 ; 0xFF where no edge
    vpmovmskb eax, ymm2
    not eax                   ; 32-bit mask of strong edge pixels across 4 blocks (8 bits each)

    ; Block 0 (bits 0..7)
    mov edx, eax
    and edx, 0xFF
    popcnt edx, edx
    cmp edx, 2
    jl .sb1
    cmp byte [r15 + r14], 0
    jne .sb1
    mov byte [r15 + r14], 4
.sb1:
    mov edx, eax
    shr edx, 8
    and edx, 0xFF
    popcnt edx, edx
    cmp edx, 2
    jl .sb2
    cmp byte [r15 + r14 + 1], 0
    jne .sb2
    mov byte [r15 + r14 + 1], 4
.sb2:
    mov edx, eax
    shr edx, 16
    and edx, 0xFF
    popcnt edx, edx
    cmp edx, 2
    jl .sb3
    cmp byte [r15 + r14 + 2], 0
    jne .sb3
    mov byte [r15 + r14 + 2], 4
.sb3:
    shr eax, 24
    popcnt eax, eax
    cmp eax, 2
    jl .sb_next
    cmp byte [r15 + r14 + 3], 0
    jne .sb_next
    mov byte [r15 + r14 + 3], 4
.sb_next:
    add r14d, 4
    jmp .sobel_x_avx2

.sobel_x_scalar:
    lea eax, [r8d - 1]
    cmp r14d, eax
    jge .sobel_next_y
    mov eax, r14d
    shl eax, 3
    add eax, 4
    movzx edx, byte [rbp + rax + 1]
    movzx r13d, byte [rbp + rax - 1]
    sub edx, r13d
    jge .sp1
    neg edx
.sp1:
    movzx r13d, byte [rbp + rax]
    mov esi, r13d
    movzx r13d, byte [r11 + rax]
    sub esi, r13d
    jge .sp2
    neg esi
.sp2:
    add edx, esi
    cmp edx, 36
    jl .sp_adv
    cmp byte [r15 + r14], 0
    jne .sp_adv
    mov byte [r15 + r14], 4
.sp_adv:
    inc r14d
    jmp .sobel_x_scalar

.sobel_next_y:
    inc r12d
    jmp .sobel_y

.sobel_done:
    mov eax, r8d
    imul eax, r9d
    vzeroupper
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

.sobel_ret0:
    xor eax, eax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret


; ---------------------------------------------------------------------------
; fast_frame_stats_avx2(const uint8_t *cur, const uint8_t *prev, int32_t len,
;                       int64_t *out_luma_sum, int64_t *out_diff_px)
; Video-rate frame summary in one pass (< 0.1 ms for 960x540 gray).
; ---------------------------------------------------------------------------
fast_frame_stats_avx2:
    push rbx
    ; rdi=cur, rsi=prev, edx=len, rcx=out_luma_sum, r8=out_diff_px
    vpxor ymm5, ymm5, ymm5    ; luma sum accumulator (4x64-bit lanes)
    vpxor ymm7, ymm7, ymm7
    mov eax, 14
    vmovd xmm6, eax
    vpbroadcastb ymm6, xmm6   ; delta threshold = 14
    xor r9, r9                ; scalar luma sum
    xor r10, r10              ; diff pixel count

.fs_avx2:
    cmp edx, 32
    jl .fs_scalar
    vmovdqu ymm0, [rdi]
    vpsadbw ymm2, ymm0, ymm7
    vpaddq ymm5, ymm5, ymm2
    test rsi, rsi
    jz .fs_next_avx2
    vmovdqu ymm1, [rsi]
    vpmaxub ymm3, ymm0, ymm1
    vpminub ymm4, ymm0, ymm1
    vpsubusb ymm3, ymm3, ymm4
    vpsubusb ymm3, ymm3, ymm6
    vpcmpeqb ymm3, ymm3, ymm7
    vpmovmskb eax, ymm3
    not eax
    popcnt eax, eax
    add r10, rax
    add rsi, 32
.fs_next_avx2:
    add rdi, 32
    sub edx, 32
    jmp .fs_avx2

.fs_scalar:
    test edx, edx
    jle .fs_finish
    movzx eax, byte [rdi]
    add r9, rax
    test rsi, rsi
    jz .fs_sc_next
    movzx ebx, byte [rsi]
    sub eax, ebx
    jge .fs_pos
    neg eax
.fs_pos:
    cmp eax, 14
    jle .fs_sc_inc
    inc r10
.fs_sc_inc:
    inc rsi
.fs_sc_next:
    inc rdi
    dec edx
    jmp .fs_scalar

.fs_finish:
    vextracti128 xmm0, ymm5, 1
    vpaddq xmm5, xmm5, xmm0
    vpshufd xmm0, xmm5, 0b01_00_11_10
    vpaddq xmm5, xmm5, xmm0
    vmovq rax, xmm5
    add rax, r9
    test rcx, rcx
    jz .fs_skip_luma
    mov [rcx], rax
.fs_skip_luma:
    test r8, r8
    jz .fs_skip_diff
    mov [r8], r10
.fs_skip_diff:
    mov rax, r10
    vzeroupper
    pop rbx
    ret


; ---------------------------------------------------------------------------
; float fast_dot_f32_avx2(const float *a, const float *b, int32_t n)
; ---------------------------------------------------------------------------
fast_dot_f32_avx2:
    vpxor ymm0, ymm0, ymm0
.dot_avx2:
    cmp edx, 8
    jl .dot_scalar
    vmovups ymm1, [rdi]
    vfmadd231ps ymm0, ymm1, [rsi]
    add rdi, 32
    add rsi, 32
    sub edx, 8
    jmp .dot_avx2
.dot_scalar:
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
.dot_tail:
    test edx, edx
    jle .dot_done
    vmovss xmm1, [rdi]
    vfmadd231ss xmm0, xmm1, [rsi]
    add rdi, 4
    add rsi, 4
    dec edx
    jmp .dot_tail
.dot_done:
    vzeroupper
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
