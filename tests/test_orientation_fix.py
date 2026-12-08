"""Check surgical placement and idempotence of the production source fix."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from apply_orientation_fix import fix_sources,routine


IBM="""! unrelated prefix
SUBROUTINE IBM_FSI_INTEGRATION(DT,TWOD,MYID)
USE IBM_MODULE
REAL*8 DT
INTEGER TWOD
IF (TWOD.EQ.0) THEN
    UC=UC_OLD
ELSE
    UC=UC_OLD
ENDIF
END
! unrelated suffix
"""
GEO="""! unrelated prefix
SUBROUTINE IBM_GEO_COMBINE_MOTION(DT)
ROT_MATX(:,:,IBODY_MENU) = ROT_MATX_S
CALL IBM_GEO_GET_MATX(DT)
END
SUBROUTINE IBM_GEO_GET_MATX(DT)
ROT_MATX_TEMP = ROT_MATX(:,:,IBODY_MENU)
ROT_MATX(:,:,IBODY_MENU)=ROT_MATX_TEMP
END
! unrelated suffix
"""


class OrientationFixTests(unittest.TestCase):
    def test_fix_targets_trial_and_geometry_commit(self):
        ibm,geo=fix_sources(IBM,GEO)
        self.assertIn("ROT_MENU_SAVED = IBODY_MENU",ibm)
        self.assertIn("IBODY_MENU = ROT_MENU_SAVED",ibm)
        self.assertIn("CALL IBM_GEO_GET_MATX(DT)",routine(ibm,"IBM_FSI_INTEGRATION")[2])
        self.assertIn("IF (FSI(IBODY_MENU).NE.1) CALL",geo)
        self.assertIn("ROT_MATX_TEMP = ROT_MATX_OLD",geo)
        for fixed in (ibm,geo):
            self.assertTrue(fixed.startswith("! unrelated prefix\n"))
            self.assertTrue(fixed.endswith("! unrelated suffix\n"))
        self.assertEqual(fix_sources(ibm,geo),(ibm,geo))

    def test_partial_or_unknown_source_is_rejected(self):
        with self.assertRaises(ValueError):
            fix_sources(IBM+"! ORIENTATION_TRIAL_FROM_OLD_V1\n",GEO)
        with self.assertRaises(ValueError):
            fix_sources(IBM,GEO.replace("CALL IBM_GEO_GET_MATX(DT)","CALL OTHER(DT)"))


if __name__=="__main__":
    unittest.main()
