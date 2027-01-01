# Turns a file into a C++ array, byte for byte:
#   cmake -DINPUT=<file> -DOUTPUT=<file.cpp> -DHEADER=<header declaring it> -DSPACE=<namespace> -DNAME=<array> -P embed.cmake
# The header must declare `extern const unsigned char NAME[];` and `extern const size_t NAMESize;`.
foreach(needed INPUT OUTPUT HEADER SPACE NAME)
    if(NOT DEFINED ${needed})
        message(FATAL_ERROR "embed.cmake: ${needed} is not given")
    endif()
endforeach()

file(READ "${INPUT}" hex HEX)
string(LENGTH "${hex}" digits)
if(digits EQUAL 0)
    message(FATAL_ERROR "embed.cmake: ${INPUT} is empty")
endif()
math(EXPR size "${digits} / 2")
# Sixteen bytes a line: each byte takes five characters once written "0x41,".
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex}")
string(REPEAT "....." 16 line)
string(REGEX REPLACE "(${line})" "    \\1\n" bytes "${bytes}")
get_filename_component(file_name "${INPUT}" NAME)

file(WRITE "${OUTPUT}" "// Made by tools/embed.cmake from ${file_name}, ${size} bytes. Not to be edited.
#include \"${HEADER}\"

namespace ${SPACE} {

const unsigned char ${NAME}[] = {
${bytes}
};
const size_t ${NAME}Size = ${size};

}  // namespace ${SPACE}
")
