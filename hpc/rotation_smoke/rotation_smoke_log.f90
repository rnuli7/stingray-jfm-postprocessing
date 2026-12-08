! Diagnostic only: reads rigid state; never changes solver motion or fields.
SUBROUTINE ROTATION_SMOKE_LOG(N, NSTART, T, DT, INSC, STAGE, MYID)
USE IBM_MODULE, ONLY: NRIGID, ROT_MATX, ROT_MATX_S, OMGX, OMGY, OMGZ, &
                     XC, YC, ZC, UC, VC, WC
IMPLICIT NONE
INTEGER, INTENT(IN) :: N, NSTART, INSC, STAGE, MYID
REAL*8, INTENT(IN) :: T, DT
INTEGER, SAVE :: LOG_UNIT = -1
LOGICAL, SAVE :: OPENED = .FALSE.
INTEGER :: I, J, IOS
REAL*8 :: GEOMETRY_MATRIX(3,3)

IF (MYID.NE.0) RETURN
IF (NRIGID.NE.1) STOP 'ROTATION_SMOKE requires one rigid body'
IF (.NOT.OPENED) THEN
    OPEN(NEWUNIT=LOG_UNIT, FILE='ROTATION_SMOKE.csv', STATUS='NEW', &
         ACTION='WRITE', IOSTAT=IOS)
    IF (IOS.NE.0) STOP 'Cannot create a fresh ROTATION_SMOKE.csv'
    WRITE(LOG_UNIT,'(A)') &
      'n,nstart,iteration,stage,t,dt,omega_x,omega_y,omega_z,cx,cy,cz,ux,uy,uz,'// &
      'r11,r12,r13,r21,r22,r23,r31,r32,r33,'// &
      'geometry_r11,geometry_r12,geometry_r13,geometry_r21,geometry_r22,geometry_r23,'// &
      'geometry_r31,geometry_r32,geometry_r33'
    OPENED = .TRUE.
ENDIF

! ROT_MATX_S is the geometry matrix from the most recent body evaluation.
! It is meaningful for this physical step only at STAGE=2 (after geometry).
GEOMETRY_MATRIX = 0.D0
IF (STAGE.EQ.2) GEOMETRY_MATRIX = ROT_MATX_S
WRITE(LOG_UNIT,'(I0,3(",",I0),29(",",ES25.16E3))') &
    N, NSTART, INSC, STAGE, T, DT, OMGX(1), OMGY(1), OMGZ(1), &
    XC(1), YC(1), ZC(1), UC(1), VC(1), WC(1), &
    ((ROT_MATX(I,J,1),J=1,3),I=1,3), ((GEOMETRY_MATRIX(I,J),J=1,3),I=1,3)
FLUSH(LOG_UNIT)
END SUBROUTINE ROTATION_SMOKE_LOG
